"""No GPU imports: train-only data, leakage-safe folds and scope rankings."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from baseline.metrics import parse_target
from scope_ensemble.core import LABELS, digest, normalize, read_jsonl, save


def load_train(data):
    rows=[];hashes={};seen=set()
    for lang in ('en','it','nl'):
        path=Path(data)/f'StereoQueerEval_{lang.upper()}_train.tsv'
        hashes[str(path)]=digest(path)
        with path.open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f,delimiter='\t'):
                sid=r['StereoQueerEval_id'].strip()
                if not sid or sid in seen:raise ValueError('Missing/duplicate train ID')
                seen.add(sid)
                # All source rows must be auditable; never silently drop invalid rows.
                if r['hate_speech'] not in ('yes_explicit','yes_implicit'):
                    raise ValueError(f'Non-hate TRAIN row {sid}: no individual/group target; define a separate task first')
                scope,_=parse_target(r['target'])
                if not r['yt_comment'].strip():raise ValueError(f'Empty comment {sid}')
                rows.append(dict(id=sid,language=lang,label=LABELS.index(scope),target=r['target'],
                    stereotype=r['stereotype'],hate_speech=r['hate_speech'],title=r['yt_title'],
                    description=r['yt_description'],comment=r['yt_comment']))
    return rows,hashes


def make_folds(rows,k,seed):
    """Union shared contexts AND repeated comments, then greedy group stratification."""
    if k<2:raise ValueError('At least two folds required')
    parent=list(range(len(rows)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):parent[find(a)]=find(b)
    maps=[{},{}]
    for i,r in enumerate(rows):
        keys=[(normalize(r['title']),normalize(r['description'])),normalize(r['comment'])]
        for table,key in zip(maps,keys):
            if key in table:union(i,table[key])
            table[key]=i
    groups=defaultdict(list)
    for i in range(len(rows)):groups[find(i)].append(i)
    groups=list(groups.values())
    if len(groups)<k:raise ValueError('Too few independent context/comment groups')
    strata=sorted({(r['language'],r['label']) for r in rows})
    totals=Counter((r['language'],r['label']) for r in rows)
    sizes=[0]*k;counts=[Counter() for _ in range(k)];assign={}
    # Seed controls deterministic tie order; no gold from VAL/TEST is read.
    import random
    rng=random.Random(seed);rng.shuffle(groups);groups.sort(key=len,reverse=True)
    for gid,indices in enumerate(groups):
        hist=Counter((rows[i]['language'],rows[i]['label']) for i in indices)
        def objective(f):
            score=0.
            for s in strata:
                target=totals[s]/k
                for j in range(k):score+=((counts[j][s]+(hist[s] if j==f else 0)-target)/max(target,1))**2
            score+=sum(((sizes[j]+(len(indices) if j==f else 0)-len(rows)/k)/len(rows))**2 for j in range(k))
            return score,sizes[f],f
        fold=min(range(k),key=objective);sizes[fold]+=len(indices);counts[fold].update(hist)
        for i in indices:assign[i]=(fold,gid)
    out=[{**r,'fold':assign[i][0],'group_id':assign[i][1]} for i,r in enumerate(rows)]
    for f in range(k):
        if not any(r['fold']==f for r in out):raise ValueError('Empty held-out fold')
        if {r['label'] for r in out if r['fold']!=f}!={0,1}:raise ValueError('Training fold missing a scope class')
    return out


def prepare(run,data,config):
    if run.exists():raise ValueError('Run exists; use a new tag or resume the frozen run')
    rows,hashes=load_train(data);cfg=json.loads(Path(config).read_text(encoding='utf-8'))
    if any(cfg[k]<1 for k in ('epochs','batch_size','gradient_accumulation')):raise ValueError('Positive epochs/batch/accumulation required')
    if not .5<cfg['alternative_probability']<=1 or not 0<cfg['epoch_disagreement_fraction']<=1:raise ValueError('Invalid review thresholds')
    base_path=Path('src/scope_ensemble/config.json');base=json.loads(base_path.read_text(encoding='utf-8'))
    if not cfg['models'] or len(cfg['models'])!=len(set(cfg['models'])):raise ValueError('Distinct model keys required')
    cfg['model_specs']={key:base['models'][key] for key in cfg['models']}
    rows=make_folds(rows,cfg['folds'],cfg['seed'])
    run.mkdir(parents=True)
    (run/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    save(run/'config.json',cfg)
    save(run/'data_report.json',dict(n=len(rows),stereotype=dict(Counter(r['stereotype'] for r in rows)),
        counts={lang:dict(Counter(LABELS[r['label']] for r in rows if r['language']==lang)) for lang in ('en','it','nl')},
        folds={str(f):dict(n=sum(r['fold']==f for r in rows),languages=dict(Counter(r['language'] for r in rows if r['fold']==f)),
            scopes=dict(Counter(LABELS[r['label']] for r in rows if r['fold']==f))) for f in range(cfg['folds'])},
        groups=len({r['group_id'] for r in rows}),selection='ALL original TRAIN rows; no stereotype filter; no curated exclusion list'))
    files=list(Path('src/scope_audit').glob('*.py'))+[Path(config),base_path,Path('scripts/run_scope_audit.sh'),Path('src/scope_ensemble/train.py'),Path('src/scope_ensemble/core.py'),Path('src/baseline/metrics.py')]+list(run.glob('*'))
    save(run/'manifest.json',{'hashes':{**hashes,**{str(p):digest(p) for p in files}}})


def verify(run):
    manifest=json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    for p,h in manifest['hashes'].items():
        if digest(p)!=h:raise ValueError('Frozen source/data changed: '+p)
    return json.loads((run/'config.json').read_text(encoding='utf-8'))


def rank_row(row,series,cfg):
    """series = per-detector held-out p_group per epoch; no calibrated confidence claim."""
    if not series or any(not values for values in series):raise ValueError('Missing detector history')
    if any(not math.isfinite(p) or not 0<=p<=1 for v in series for p in v):raise ValueError('Invalid probability')
    finals=[v[-1] for v in series];mean=sum(finals)/len(finals)
    gold_p=mean if row['label']==1 else 1-mean
    predictions=[int(p>=.5) for p in finals];pred=int(mean>=.5)
    disagree=sum(int(p>=.5)!=row['label'] for v in series for p in v)/sum(map(len,series))
    alternative_probs=[1-p if row['label']==1 else p for p in finals]
    high=(len(series)>=2 and all(p>=cfg['alternative_probability'] for p in alternative_probs)
          and disagree>=cfg['epoch_disagreement_fraction'])
    flag='high_priority_review' if high else 'disagreement_review' if pred!=row['label'] else 'not_flagged'
    return dict(**row,gold_scope=LABELS[row['label']],suggested_scope=LABELS[pred],p_group=mean,
                gold_probability=gold_p,suspicion_score=1-gold_p,
                detector_p_group=finals,epoch_disagreement_fraction=disagree,
                detector_spread=max(finals)-min(finals),flag=flag,
                reason='All detectors consistently oppose gold with high raw probability' if high else
                       'Mean out-of-fold prediction opposes gold; ambiguity/model bias possible' if pred!=row['label'] else
                       'No mean scope disagreement; not proof gold is correct')


def aggregate(run):
    cfg=verify(run);rows=read_jsonl(run/'train.jsonl');cache={}
    for model in cfg['models']:
        for fold in range(cfg['folds']):
            folder=run/'detectors'/model/f'fold_{fold}'
            done=json.loads((folder/'completed.json').read_text(encoding='utf-8'))
            if digest(folder/'heldout.json')!=done['sha256']:raise ValueError('Detector output changed')
            preds=json.loads((folder/'heldout.json').read_text(encoding='utf-8'))
            expected={r['id'] for r in rows if r['fold']==fold}
            if len(preds)!=len(expected) or {p['id'] for p in preds}!=expected:raise ValueError('Invalid fold coverage')
            for p in preds:
                if len(p['p_group_epochs'])!=cfg['epochs']:raise ValueError('Incomplete epochs')
                cache[model,p['id']]=p['p_group_epochs']
    ranked=[rank_row(r,[cache[m,r['id']] for m in cfg['models']],cfg) for r in rows]
    if cfg['cleanlab']:
        import numpy as np
        from cleanlab.filter import find_label_issues
        probs=np.array([[1-r['p_group'],r['p_group']] for r in ranked])
        issues=find_label_issues(labels=np.array([r['label'] for r in ranked]),pred_probs=probs)
        for r,flag in zip(ranked,issues):r['cleanlab_issue']=bool(flag)
    ranked.sort(key=lambda r:(-r['suspicion_score'],r['id']))
    for i,r in enumerate(ranked,1):r['rank']=i
    save(run/'ranked_samples.json',ranked)
    save(run/'suspects.json',[r for r in ranked if r['flag']!='not_flagged'])
    fields=['rank','id','language','stereotype','gold_scope','suggested_scope','suspicion_score','gold_probability','p_group','epoch_disagreement_fraction','detector_spread','flag','reason','fold','group_id','target','title','description','comment']
    if cfg['cleanlab']:fields+=['cleanlab_issue']
    with (run/'ranked_samples.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r[k] for k in fields} for r in ranked)
    from scope_ensemble.core import evaluate
    save(run/'results.json',dict(n=len(rows),flags=dict(Counter(r['flag'] for r in ranked)),
        oof_metrics=evaluate(ranked,[r['p_group'] for r in ranked]),
        warning='Ranking of scope suspicions, not verified errors. Probabilities are uncalibrated. No rows removed; no VAL/TEST used.'))
    lines=['# Scope TRAIN audit','','Ranked suspicions, not corrected gold. No data deleted. No VAL/TEST used.','',
           '| Rank | ID | Language | Gold | Suggested | Suspicion | Review flag |','|---:|---|---|---|---|---:|---|']
    for r in ranked[:100]:lines.append(f"| {r['rank']} | {r['id']} | {r['language']} | {r['gold_scope']} | {r['suggested_scope']} | {r['suspicion_score']:.4f} | {r['flag']} |")
    (run/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','verify','rank'))
    p.add_argument('--run',type=Path,required=True);p.add_argument('--data',default='archive');p.add_argument('--config',default='src/scope_audit/config.json')
    a=p.parse_args()
    if a.action=='prepare':prepare(a.run,a.data,a.config)
    elif a.action=='rank':aggregate(a.run)
    else:verify(a.run)
    print('Scope audit '+a.action+' PASS',flush=True)


if __name__=='__main__':main()
