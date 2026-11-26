"""Isolated follow-up suite: sequential fits, frozen inputs, incremental results.csv."""
import argparse
import gc
import json
import os
from pathlib import Path

from scope_ensemble.core import digest, load_data, read_jsonl, save
from scope_trials.suite import reviewed_pair_config, write_rows
from .registry import collect, record, write_csv

def plan(cfg):
    cases = []
    # Same seeds in each family; long vs short starts fresh because LR schedules differ.
    for seed in (42, 17, 123):
        for family, epochs, power in [('control_3ep',3,1.), ('long_8ep',8,1.),
                                      ('long_sqrt_weights',8,.5), ('long_unweighted',8,0.)]:
            cases.append({'name':f'{family}_seed_{seed}', 'config':{
                **cfg, 'seed':seed, 'epochs':epochs, 'patience':3,
                'class_weight_power':power, 'diagnose_train':True}})
    for family,key in [('reviewed_pair','reviewed_pairs_file'),('reviewed_evidence','evidence_file')]:
        cases.append({'name':family+'_seed_42','requires':key,'config':{
            **cfg, 'seed':42,'epochs':8,'patience':3,'diagnose_train':True}})
    return cases

def prepare(run, data, pairs=None, evidence=None, reference=Path('runs/scope_ensemble/scope_v1')):
    if run.exists(): raise ValueError('Run exists; inspect its job_id.txt before resuming')
    splits, hashes = load_data(data)
    cfg = json.loads(Path('src/scope_ensemble/config.json').read_text())
    cfg.update(models={'deberta':cfg['models']['deberta']}, updates_per_epoch=96,
               reviewed_pairs_file=str(pairs) if pairs else None, evidence_file=None,
               inference_policy='FP32_batch1_dynamic_TF32off', reference=str(reference))
    reference_files=[reference/'config.json']+[reference/f'{s}.jsonl' for s in ('train','val','test')]
    reference_files += [reference/key/'completed.json' for key in ('deberta','roberta','modernbert')]
    for path in reference_files:
        if not path.is_file():raise ValueError('Missing ensemble reference: '+str(path))
    for split,rows in splits.items():
        if read_jsonl(reference/f'{split}.jsonl')!=rows:raise ValueError('Reference data differs: '+split)
    # Attach evidence only to its explicitly named experiment.
    cfg['reviewed_evidence_path'] = str(evidence) if evidence else None
    if pairs: reviewed_pair_config(pairs, splits['train'])
    cases = plan(cfg)
    for case in cases:
        if case.get('requires') == 'evidence_file':
            case['config']['evidence_file'] = cfg['reviewed_evidence_path']
    run.mkdir(parents=True)
    save(run/'config.json',cfg); save(run/'plan.json',cases)
    for split,rows in splits.items(): write_rows(run/f'{split}.jsonl',rows)
    sources = list(Path('src/scope_fixes').glob('*.py')) + list(Path('src/scope_trials').glob('*.py')) + [Path('src/scope_ensemble/core.py'),Path('src/scope_ensemble/config.json'),Path('scripts/submit_scope_fixes.sh'),Path('scripts/run_scope_fixes.sh')]
    paths = sources + reference_files + list(run.glob('*.json')) + list(run.glob('*.jsonl'))
    if pairs: paths.append(Path(pairs))
    if evidence: paths.append(Path(evidence))
    save(run/'manifest.json',{'hashes':{str(p):digest(p) for p in paths},'archive_hashes':hashes})
    save(run/'experiment_status.json',{case['name']:{'status':'PENDING'} for case in cases})
    refresh(run)

def verify(run):
    manifest=json.loads((run/'manifest.json').read_text())
    for path,expected in {**manifest['hashes'],**manifest['archive_hashes']}.items():
        if digest(path)!=expected: raise ValueError(f'Frozen input changed: {path}')

def refresh(run):
    states=json.loads((run/'experiment_status.json').read_text())
    cases=json.loads((run/'plan.json').read_text())
    records=[record(run,c['name'],run/'experiments'/c['name'],
        states[c['name']]['status'],states[c['name']].get('error','')) for c in cases]
    if (run/'ensemble_records.json').exists():records+=json.loads((run/'ensemble_records.json').read_text())
    for folder in sorted((run/'reference_fp32').glob('*')):
        if (folder/'metrics.json').exists():records.append(record(run,'reference_fp32/'+folder.name,folder))
    write_csv(run/'results.csv',records)
    collect([Path('runs'),Path('results/hpc')],Path('results.csv'))

def materialize(run,name,splits,cfg):
    folder=run/'experiments'/name
    marker=folder/'inputs.json'
    import hashlib
    signature=hashlib.sha256(json.dumps({'splits':splits,'cfg':cfg},sort_keys=True).encode()).hexdigest()
    if marker.exists():
        prior=json.loads(marker.read_text())
        if prior['signature']!=signature:raise ValueError('Experiment input changed')
        for path,expected in prior['hashes'].items():
            if digest(path)!=expected:raise ValueError('Materialized input changed')
    else:
        if folder.exists():raise ValueError('Incomplete materialization; inspect experiment directory')
        folder.mkdir(parents=True)
        save(folder/'config.json',cfg)
        for split,rows in splits.items():write_rows(folder/f'{split}.jsonl',rows)
        save(marker,{'signature':signature,'hashes':{str(p):digest(p) for p in folder.iterdir() if p.is_file()}})
    return folder

def run_all(run):
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_ARRAY_TASK_ID'):
        raise RuntimeError('Use one non-array Slurm job')
    verify(run)
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    from .engine import train_one
    splits={s:read_jsonl(run/f'{s}.jsonl') for s in ('train','val','test')}
    from .ensembles import reference_evaluation, build
    cfg=json.loads((run/'config.json').read_text())
    print('[reference] Re-evaluating all three old backbones in FP32 batch 1',flush=True)
    reference_evaluation(run,splits,cfg['reference']);refresh(run)
    cases=json.loads((run/'plan.json').read_text())
    states=json.loads((run/'experiment_status.json').read_text())
    for case in cases:
        verify(run)
        name=case['name'];cfg=case['config']
        if case.get('requires') and not cfg.get(case['requires']):
            states[name]={'status':'SKIPPED','error':'Missing reviewed TRAIN annotations'}
            save(run/'experiment_status.json',states);refresh(run);continue
        states[name]={'status':'RUNNING'};save(run/'experiment_status.json',states);refresh(run)
        print('[experiment]',name,flush=True)
        try:
            if case.get('requires')=='reviewed_pairs_file':
                cfg={**cfg,'reviewed_pairs':reviewed_pair_config(cfg['reviewed_pairs_file'],splits['train'])}
            destination=materialize(run,name,splits,cfg)
            train_one('deberta',destination,cfg)
            states[name]={'status':'COMPLETED'}
        except Exception as exc:
            states[name]={'status':'FAILED','error':f'{type(exc).__name__}: {exc}'}
            print('[failed]',name,states[name]['error'],flush=True)
        finally:
            gc.collect();torch.cuda.empty_cache()
            save(run/'experiment_status.json',states);refresh(run)
    completed=[(c['name'],json.loads((run/'experiments'/c['name']/'deberta/metrics.json').read_text())) for c in cases if states[c['name']]['status']=='COMPLETED']
    winner=max(completed,key=lambda x:x[1]['val']['mean_language_macro_f1'])[0] if completed else None
    save(run/'selection.json',{'selected_by':'validation mean-language Macro-F1 only','winner':winner})
    build(run,splits);refresh(run)
    if any(s['status']=='FAILED' for s in states.values()):raise RuntimeError('Failed experiments; inspect results.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','registry'])
    p.add_argument('--run',type=Path,default=Path('runs/scope_fixes/scope_fixes_v1'))
    p.add_argument('--data',default='archive');p.add_argument('--pairs',type=Path);p.add_argument('--evidence',type=Path)
    p.add_argument('--reference',type=Path,default=Path('runs/scope_ensemble/scope_v1'))
    a=p.parse_args()
    if a.action=='prepare':prepare(a.run,a.data,a.pairs,a.evidence,a.reference)
    elif a.action=='run':run_all(a.run)
    else:collect([Path('runs'),Path('results/hpc')],Path('results.csv'))
