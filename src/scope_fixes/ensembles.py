"""FP32 checkpoint re-evaluation and validation-only complementary ensembles."""
import gc
import itertools
import json
from pathlib import Path

from scope_ensemble.core import align, digest, evaluate, read_jsonl, save
from scope_trials.suite import write_rows
from .registry import aggregate_record

def average(columns, weights=None):
    if not columns or len({len(c) for c in columns}) != 1:
        raise ValueError('Nonempty equally sized probability columns required')
    weights=weights or [1/len(columns)]*len(columns)
    if len(weights)!=len(columns) or abs(sum(weights)-1)>1e-8:
        raise ValueError('Normalized weights required')
    return [sum(w*p for w,p in zip(weights,ps)) for ps in zip(*columns)]

def greedy_selection(rows, candidates, max_members=5):
    """Only validation rows/probabilities enter member selection. Fixed threshold .5."""
    if not candidates:raise ValueError('No validation candidates')
    objective=lambda names:evaluate(rows,average([candidates[n] for n in names]))['mean_language_macro_f1']
    selected=[max(sorted(candidates),key=lambda n:objective([n]))]
    history=[{'members':selected[:],'val_score':objective(selected)}]
    while len(selected)<min(max_members,len(candidates)):
        remaining=[n for n in sorted(candidates) if n not in selected]
        best=max(remaining,key=lambda n:objective(selected+[n]))
        score=objective(selected+[best])
        if score<=history[-1]['val_score']+1e-12:break
        selected.append(best);history.append({'members':selected[:],'val_score':score})
    return selected,history

def infer_checkpoint(checkpoint, rows, cfg, key):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from .engine import encode_rows, prediction_records
    checkpoint=Path(checkpoint)
    done=json.loads((checkpoint.parent/'completed.json').read_text())
    for path,expected in done['hashes'].items():
        if 'best' in Path(path).parts and digest(path)!=expected:
            raise ValueError('Reference checkpoint changed: '+path)
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,use_fast=key!='deberta',local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(checkpoint,torch_dtype=torch.float32,
                attn_implementation='eager',local_files_only=True).to('cuda').eval()
    features,_=encode_rows(rows,tokenizer,cfg)
    sums=[0.]*len(rows);counts=[0]*len(rows)
    with torch.inference_mode():
        for feature in features:
            batch=tokenizer.pad([feature['encoding']],padding=True,return_tensors='pt')
            prob=model(**{k:v.to('cuda') for k,v in batch.items()}).logits.float().softmax(-1)[0,1].item()
            i=feature['row'];sums[i]+=prob;counts[i]+=1
    del model;gc.collect();torch.cuda.empty_cache()
    return prediction_records(rows,[s/c for s,c in zip(sums,counts)])

def reference_evaluation(run,splits,reference):
    ref=Path(reference);cfg=json.loads((ref/'config.json').read_text())
    for split,rows in splits.items():
        if read_jsonl(ref/f'{split}.jsonl')!=rows:raise ValueError('Reference split differs: '+split)
    for key in ('deberta','roberta','modernbert'):
        folder=run/'reference_fp32'/key
        if (folder/'completed.json').exists():
            for p,h in json.loads((folder/'completed.json').read_text())['hashes'].items():
                if digest(p)!=h:raise ValueError('Reference output changed')
            continue
        metrics={}
        for split in ('val','test'):
            preds=infer_checkpoint(ref/key/'best',splits[split],cfg,key)
            write_rows(folder/f'{split}_predictions.jsonl',preds)
            metrics[split]=evaluate(splits[split],align(splits[split],preds))
        save(folder/'metrics.json',metrics)
        save(folder/'completed.json',{'hashes':{str(p):digest(p) for p in folder.glob('*') if p.is_file()}})

def build(run,splits):
    """Select on validation, then apply the frozen members/weights/threshold to test."""
    candidates={}
    for folder in sorted((run/'reference_fp32').iterdir()):
        if (folder/'metrics.json').exists():candidates['old_'+folder.name]=folder
    for folder in sorted((run/'experiments').iterdir()):
        if (folder/'deberta/completed.json').exists():candidates[folder.name]=folder/'deberta'
    probabilities={split:{name:align(splits[split],read_jsonl(folder/f'{split}_predictions.jsonl')) for name,folder in candidates.items()} for split in ('val','test')}
    old=['old_deberta','old_roberta','old_modernbert']
    policies={'old_equal_fp32':{'members':old,'threshold':.5},
              'all_equal_fp32':{'members':sorted(candidates),'threshold':.5}}
    selected,history=greedy_selection(splits['val'],probabilities['val'])
    policies['validation_greedy_fp32']={'members':selected,'threshold':.5}
    best=None
    for a in range(11):
        for b in range(11-a):
            weights=[a/10,b/10,(10-a-b)/10]
            values=average([probabilities['val'][n] for n in old],weights)
            for threshold in (.3,.35,.4,.45,.5,.55,.6,.65,.7):
                score=evaluate(splits['val'],values,threshold)['mean_language_macro_f1']
                if best is None or score>best[0]:best=(score,weights,threshold)
    policies['old_val_weighted_fp32']={'members':old,'weights':best[1],'threshold':best[2]}
    # Persist the policy before evaluating selected ensembles on TEST.
    save(run/'ensemble_selection.json',{'policies':policies,'greedy_history':history,
        'selection_split':'val','candidate_count':len(candidates),'warning':'Validation search is exploratory; test was previously observed.'})
    from .engine import prediction_records
    records=[]
    for name,policy in policies.items():
        folder=run/'ensembles'/name;metrics={}
        for split in ('val','test'):
            values=average([probabilities[split][n] for n in policy['members']],policy.get('weights'))
            threshold=policy['threshold']
            metrics[split]=evaluate(splits[split],values,threshold)
            preds=prediction_records(splits[split],values)
            for r,p in zip(preds,values):r['predicted_label']='group' if p>=threshold else 'individual'
            write_rows(folder/f'{split}_predictions.jsonl',preds)
        save(folder/'metrics.json',metrics);save(folder/'policy.json',policy)
        records.append(aggregate_record(run,'ensemble/'+name,folder,metrics['test'],metrics['val']))
    # Validation error overlap, not TEST error overlap, informs complementarity analysis.
    overlap=[]
    for a,b in itertools.combinations(sorted(candidates),2):
        ea={i for i,(r,p) in enumerate(zip(splits['val'],probabilities['val'][a])) if int(p>=.5)!=r['label']}
        eb={i for i,(r,p) in enumerate(zip(splits['val'],probabilities['val'][b])) if int(p>=.5)!=r['label']}
        overlap.append({'a':a,'b':b,'both_wrong':len(ea&eb),'a_wrong_b_correct':len(ea-eb),'b_wrong_a_correct':len(eb-ea)})
    save(run/'validation_error_overlap.json',overlap)
    save(run/'ensemble_records.json',records)
    return records
