"""One-process sequential experimental suite, executed in ONE Slurm allocation."""
import argparse
import gc
import json
import os
import subprocess
import sys
from pathlib import Path

from scope_ensemble.core import LANGUAGES,digest,save,load_data,read_jsonl,align,evaluate
from .logic import group_folds,balanced_language_subset


def write_rows(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')


def sources():
    return sorted(list(Path('src/scope_trials').glob('*.py'))+[Path('src/scope_ensemble/core.py'),Path('src/scope_ensemble/config.json'),
        Path('src/scope_strategies/engine.py'),Path('analysis/scope_ensemble/diagnose_inference.py'),
        Path('scripts/run_scope_trials.sh'),Path('scripts/submit_scope_trials.sh')])


def prepare(run,data,reference):
    if run.exists():raise ValueError('Run already exists; inspect queue and job_id.txt')
    splits,hashes=load_data(data)
    cfg=json.loads(Path('src/scope_ensemble/config.json').read_text())
    cfg.update(models={'deberta':cfg['models']['deberta']},epochs=3,patience=3,updates_per_epoch=96,
               inference_policy='FP32_batch1_dynamic_TF32off',reference=str(reference),evidence_file=None,reviewed_pairs_file=None)
    if os.environ.get('REVIEWED_EVIDENCE'):cfg['evidence_file']=os.environ['REVIEWED_EVIDENCE']
    if os.environ.get('REVIEWED_PAIRS'):cfg['reviewed_pairs_file']=os.environ['REVIEWED_PAIRS']
    reference_files=[reference/'config.json',reference/'test.jsonl',reference/'val.jsonl']
    for stage in ('multilingual','mono_en','mono_it','mono_nl','adapt_en','adapt_it','adapt_nl'):
        reference_files.append(reference/stage/'deberta/completed.json')
    for key in ('evidence_file','reviewed_pairs_file'):
        if cfg[key]:reference_files.append(Path(cfg[key]))
    run.mkdir(parents=True)
    save(run/'config.json',cfg)
    for split,rows in splits.items():write_rows(run/f'{split}.jsonl',rows)
    save(run/'manifest.json',{'source_hashes':{str(p):digest(p) for p in sources()},'data_hashes':hashes,
        'reference_hashes':{str(p):digest(p) for p in reference_files},
        'input_hashes':{str(p):digest(p) for p in run.iterdir() if p.is_file()}})


def verify(run):
    m=json.loads((run/'manifest.json').read_text())
    for hashes in m.values():
        for path,expected in hashes.items():
            if digest(path)!=expected:raise ValueError(f'Frozen input changed: {path}')
    return json.loads((run/'config.json').read_text())


def stage_inputs(run,name,splits,cfg):
    folder=run/'stages'/name;folder.mkdir(parents=True,exist_ok=True)
    payload={'config':cfg,'data':splits}
    signature=__import__('hashlib').sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    marker=folder/'inputs_signature.json'
    if marker.exists():
        stored=json.loads(marker.read_text())
        if stored['sha256']!=signature:raise ValueError(f'Stage input changed: {name}')
        for path,expected in stored['file_hashes'].items():
            if digest(path)!=expected:raise ValueError(f'Stage file changed: {path}')
    else:
        for split,rows in splits.items():write_rows(folder/f'{split}.jsonl',rows)
        save(folder/'config.json',cfg)
        paths=[folder/'config.json']+[folder/f'{split}.jsonl' for split in splits]
        save(marker,{'sha256':signature,'file_hashes':{str(p):digest(p) for p in paths}})
    return folder


def infer_reference(checkpoint,rows,cfg):
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    from .engine import encode_rows,prediction_records
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,use_fast=False,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(checkpoint,torch_dtype=torch.float32,
                    attn_implementation='eager',local_files_only=True).to('cuda').eval()
    features,_=encode_rows(rows,tokenizer,cfg)
    sums=[0.]*len(rows);counts=[0]*len(rows)
    with torch.inference_mode():
        for feature in features:
            batch=tokenizer.pad([feature['encoding']],return_tensors='pt',padding=True)
            p=model(**{k:v.to('cuda') for k,v in batch.items()}).logits.float().softmax(-1)[0,1].item()
            i=feature['row'];sums[i]+=p;counts[i]+=1
    del model;gc.collect();torch.cuda.empty_cache()
    return prediction_records(rows,[s/c for s,c in zip(sums,counts)])


def re_evaluate(run,cfg):
    from analysis.scope_ensemble.diagnose_inference import differences
    ref=Path(cfg['reference']);output=run/'reference_fp32';output.mkdir(exist_ok=True)
    signatures={};stage_predictions={}
    for stage in ('multilingual','mono_en','mono_it','mono_nl','adapt_en','adapt_it','adapt_nl'):
        done=json.loads((ref/stage/'deberta/completed.json').read_text())
        for path,expected in done['hashes'].items():
            if '/best/' in str(path).replace('\\','/') and digest(path)!=expected:raise ValueError('Reference checkpoint changed')
        signatures[stage]={Path(p).name:h for p,h in done['hashes'].items() if '/best/' in str(p).replace('\\','/')}
        metrics={}
        for split in ('val','test'):
            rows=read_jsonl(ref/stage/f'{split}.jsonl')
            preds=infer_reference(ref/stage/'deberta/best',rows,cfg)
            write_rows(output/stage/f'{split}_predictions.jsonl',preds)
            metrics[split]=evaluate(rows,align(rows,preds))
            stage_predictions[stage,split]=preds
        save(output/stage/'metrics.json',metrics)
    gate={}
    for lang in ('en','nl'):
        stage='adapt_'+lang
        if signatures[stage]!=signatures['multilingual']:
            gate[lang]={'status':'different_checkpoint_not_comparable'};continue
        for split in ('val','test'):
            a={r['id']:r['p_group'] for r in stage_predictions['multilingual',split] if r['language']==lang}
            b={r['id']:r['p_group'] for r in stage_predictions[stage,split]}
            gate[lang+'_'+split]=differences(a,b)
            if gate[lang+'_'+split]['max_probability_delta']>1e-5:
                save(output/'invariance_gate.json',gate)
                raise RuntimeError('FP32 batch-1 same-checkpoint invariance failed; no new training started')
    save(output/'invariance_gate.json',gate)


def oof_training(run,splits,cfg):
    from .engine import train_one
    train=splits['train'];assignments=group_folds(train)
    save(run/'oof/fold_assignments.json',assignments)
    preds=[]
    for fold in range(3):
        fit=[r for r in train if assignments[r['id']]!=fold]
        holdout=[r for r in train if assignments[r['id']]==fold]
        child={**cfg,'epochs':2,'patience':3,'updates_per_epoch':None,'select_last':True,'evidence_file':None}
        folder=stage_inputs(run,f'oof_{fold}',{'train':fit,'val':holdout,'test':holdout},child)
        train_one('deberta',folder,child)
        preds.extend(read_jsonl(folder/'deberta/val_predictions.jsonl'))
    probabilities=align(train,preds)
    write_rows(run/'oof/predictions.jsonl',preds)
    ranked=[];hard=[]
    for row,p in zip(train,probabilities):
        confidence=p if row['label'] else 1-p
        ranked.append({'id':row['id'],'language':row['language'],'source_split':'train','fold':assignments[row['id']],
            'p_true':confidence,'p_group':p,'review_only':True})
        # Existing original gold only; uncertain extreme disagreements are not upweighted.
        if .15<=confidence<.65:hard.append(row['id'])
    ranked.sort(key=lambda r:r['p_true'])
    write_rows(run/'oof/review_priority.jsonl',ranked)
    save(run/'oof/hard_ids.json',hard)
    return hard


def plan(splits,cfg,hard,run):
    cases=[]
    def add(name,data=None,**kwargs):cases.append((name,data or splits,{**cfg,'evidence_file':None,**kwargs}))
    add('multi_baseline')
    for lang in LANGUAGES:
        only={s:[r for r in rows if r['language']==lang] for s,rows in splits.items()}
        add('mono_update_'+lang,only,validation_language=lang)
        mixed={**splits,'train':balanced_language_subset(splits['train'],len(only['train']))}
        add('multi_size_'+lang,mixed,validation_language=lang)
    add('hard_replay',replay_hard_ids=hard)
    add('supervised_contrastive',contrastive_lambda=.1)
    add('replay_contrastive',replay_hard_ids=hard,contrastive_lambda=.1)
    add('comment_only',comment_only=True)
    add('longer_description',description_tokens=192)
    for lang in LANGUAGES:
        only={s:[r for r in rows if r['language']==lang] for s,rows in splits.items()}
        add('adapt_'+lang,only,initial_model=str(run/'stages/multi_baseline/deberta/best'),
            learning_rate=5e-6,epochs=2,updates_per_epoch=None,validation_language=lang)
    for seed in (17,123):
        add('baseline_seed_'+str(seed),seed=seed)
        add('replay_seed_'+str(seed),seed=seed,replay_hard_ids=hard)
    return cases


def reviewed_pair_config(path,rows):
    lookup={r['id']:r for r in rows};pairs=read_jsonl(path)
    for pair in pairs:
        if pair.get('reviewed') is not True or pair.get('source_split')!='train':raise ValueError('Reviewed TRAIN pairs only')
        a=lookup[pair['individual_id']];b=lookup[pair['group_id']]
        if a['label']!=0 or b['label']!=1:raise ValueError('Pair labels conflict with original train')
    if not pairs:raise ValueError('Empty reviewed pair file')
    return pairs


def run_all(run):
    cfg=verify(run)
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Use ONE Slurm job')
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    from .gpu_smoke import check
    check(run)
    splits={s:read_jsonl(run/f'{s}.jsonl') for s in ('train','val','test')}
    # Diagnostic runs as a child PROCESS in the same allocation, not another job.
    previous_audit=json.loads((run/'audit_location.json').read_text())['path'] if (run/'audit_location.json').exists() else str(run/'inference_audit')
    if not (Path(previous_audit)/'summary.json').exists():
        audit=run/'inference_audit'
        if audit.exists():
            audit=run/('inference_audit_retry_'+__import__('time').strftime('%Y%m%d_%H%M%S'))
        subprocess.run([sys.executable,'-B','-m','analysis.scope_ensemble.diagnose_inference','--run',cfg['reference'],'--output',str(audit)],check=True)
        save(run/'audit_location.json',{'path':str(audit)})
    if not (run/'reference_fp32/invariance_gate.json').exists():re_evaluate(run,cfg)
    else:
        gate=json.loads((run/'reference_fp32/invariance_gate.json').read_text())
        if any(v.get('max_probability_delta',0)>1e-5 for v in gate.values()):raise RuntimeError('Prior invariance gate failed')
    hard=oof_training(run,splits,cfg)
    from .engine import train_one
    cases=plan(splits,cfg,hard,run)
    optional={}
    if cfg['reviewed_pairs_file']:
        pairs=reviewed_pair_config(cfg['reviewed_pairs_file'],splits['train'])
        cases.append(('reviewed_pair_margin',splits,{**cfg,'reviewed_pairs':pairs}))
    else:optional['reviewed_pair_margin']='SKIPPED: no reviewed TRAIN pair annotations provided'
    if cfg['evidence_file']:cases.append(('reviewed_evidence',splits,cfg))
    else:optional['reviewed_evidence']='SKIPPED: no reviewed TRAIN token evidence provided'
    reports={};failures={}
    for name,data,child in cases:
        verify(run)
        print('[experiment] START',name,flush=True)
        try:
            if child.get('initial_model') and not Path(child['initial_model']).exists():raise RuntimeError('Missing parent checkpoint')
            folder=stage_inputs(run,name,data,child)
            if child.get('initial_model'):
                parent=Path(child['initial_model']).parent
                parent_done=json.loads((parent/'completed.json').read_text())
                provenance={path:h for path,h in parent_done['hashes'].items() if '/best/' in path.replace('\\','/')}
                for path,expected in provenance.items():
                    if digest(path)!=expected:raise ValueError('Initialization weights changed')
                proof=folder/'initialization.json'
                if proof.exists() and json.loads(proof.read_text())!=provenance:raise ValueError('Adaptation provenance changed')
                save(proof,provenance)
            train_one('deberta',folder,child)
            reports[name]=json.loads((folder/'deberta/metrics.json').read_text())
        except Exception as exc:
            failures[name]=f'{type(exc).__name__}: {exc}'
            print('[experiment] FAILED',name,failures[name],flush=True)
            gc.collect();torch.cuda.empty_cache()
        gc.collect();torch.cuda.empty_cache()
        save(run/'experiment_status.json',{'completed':list(reports),'failed':failures,'optional':optional})
    # Combine language-specific checkpoints on disjoint language subsets.
    for family,prefix in (('mono_update_combined','mono_update_'),('adapt_combined','adapt_'),('multi_size_combined','multi_size_')):
        if not all(prefix+lang in reports for lang in LANGUAGES):continue
        aggregate={}
        for split in ('val','test'):
            records=[]
            for lang in LANGUAGES:
                records.extend(p for p in read_jsonl(run/'stages'/(prefix+lang)/'deberta'/f'{split}_predictions.jsonl') if p['language']==lang)
            aggregate[split]=evaluate(splits[split],align(splits[split],records))
            write_rows(run/'comparison'/family/f'{split}_predictions.jsonl',records)
        reports[family]=aggregate
    eligible={name:r for name,r in reports.items() if set(r['val']['per_language'])==set(LANGUAGES) and not name.startswith('multi_size_') and '_seed_' not in name}
    winner=max(eligible,key=lambda n:eligible[n]['val']['mean_language_macro_f1']) if eligible else None
    import statistics
    variability={}
    for family,names in {'baseline':['multi_baseline','baseline_seed_17','baseline_seed_123'],
                         'replay':['hard_replay','replay_seed_17','replay_seed_123']}.items():
        available=[reports[n] for n in names if n in reports]
        variability[family]={'n_seeds':len(available)}
        for split in ('val','test'):
            values=[r[split]['mean_language_macro_f1'] for r in available]
            variability[family][split]={'mean':statistics.mean(values) if values else None,
                'sample_std':statistics.stdev(values) if len(values)>1 else None}
    save(run/'comparison/metrics.json',{'experiments':reports,'failures':failures,'optional':optional,
        'validation_selected_global_experiment':winner,'hard_replay_train_ids':len(hard),
        'seed_variability':variability,
        'note':'No test-based optimization; same-context OOF fixed-last-epoch. Evidence/pair annotations required. Extra seeds measure variation, not independent new methods.'})
    lines=['# Scope optimization suite','','| Experiment | Validation mean-language F1 | Test pooled F1 | EN | IT | NL |','|---|---:|---:|---:|---:|---:|']
    for name,r in reports.items():
        values=[r['test']['per_language'].get(lang,{}).get('macro_f1') for lang in LANGUAGES]
        formatted=['-' if value is None else f'{value:.2%}' for value in values]
        lines.append(f"| {name} | {r['val']['mean_language_macro_f1']:.2%} | {r['test']['pooled']['macro_f1']:.2%} | "+' | '.join(formatted)+' |')
    lines+=['',f'Validation-selected global candidate: {winner}',f'Optional branches: {optional}',f'Failures: {failures}']
    (run/'comparison/REPORT.md').write_text('\n'.join(lines)+'\n')
    if failures:raise RuntimeError('Some experiments failed; see experiment_status.json. Completed results retained.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','verify','run'))
    p.add_argument('--run',type=Path,required=True);p.add_argument('--data',default='archive')
    p.add_argument('--reference',type=Path,default=Path('runs/scope_strategies/scope_lang_v1'))
    a=p.parse_args()
    if a.action=='prepare':prepare(a.run,a.data,a.reference)
    elif a.action=='verify':verify(a.run);print('Frozen suite PASS')
    else:run_all(a.run)
