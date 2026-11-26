"""CPU-only CSV registry; reads existing artifacts without running models."""
import csv
import json
import os
from pathlib import Path

FIELDS = ['run', 'experiment', 'status', 'seed', 'best_epoch', 'val_mean_language_f1',
          'test_pooled_f1', 'test_accuracy', 'en_f1', 'it_f1', 'nl_f1',
          'individual_f1', 'group_f1', 'individual_to_group', 'group_to_individual',
          'artifact_dir', 'error']

def write_csv(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    os.replace(temporary, path)

def record(run, name, folder, status='COMPLETED', error=''):
    row = dict.fromkeys(FIELDS, '')
    row.update(run=run.name, experiment=name, status=status, artifact_dir=str(folder), error=error)
    config = folder / 'config.json'
    if config.exists(): row['seed'] = json.loads(config.read_text(encoding='utf-8-sig')).get('seed', '')
    model = folder / 'deberta'
    metrics = model / 'metrics.json'
    if not metrics.exists(): metrics = folder / 'metrics.json'
    if metrics.exists() and status == 'COMPLETED':
        m = json.loads(metrics.read_text(encoding='utf-8-sig'))
        val, test = m['val'], m['test']
        pooled = test['pooled']
        row.update(val_mean_language_f1=val['mean_language_macro_f1'], test_pooled_f1=pooled['macro_f1'],
                   test_accuracy=pooled['accuracy'])
        for lang in ('en', 'it', 'nl'): row[lang+'_f1'] = test['per_language'].get(lang, {}).get('macro_f1', '')
        for label in ('individual', 'group'): row[label+'_f1'] = pooled['classes'][label]['f1']
        cm = pooled['confusion_matrix_gold_rows']
        row.update(individual_to_group=cm[0][1], group_to_individual=cm[1][0])
        best = model / 'best_validation.json'
        if best.exists(): row['best_epoch'] = json.loads(best.read_text())['epoch']
    return row

def aggregate_record(run,name,folder,test,val=None):
    row=dict.fromkeys(FIELDS,'')
    row.update(run=run.name,experiment=name,status='COMPLETED',artifact_dir=str(folder),
               test_pooled_f1=test['pooled']['macro_f1'],test_accuracy=test['pooled']['accuracy'])
    if val:row['val_mean_language_f1']=val['mean_language_macro_f1']
    for lang in ('en','it','nl'):row[lang+'_f1']=test['per_language'].get(lang,{}).get('macro_f1','')
    for label in ('individual','group'):row[label+'_f1']=test['pooled']['classes'][label]['f1']
    cm=test['pooled']['confusion_matrix_gold_rows']
    row.update(individual_to_group=cm[0][1],group_to_individual=cm[1][0])
    return row

def collect(roots, output):
    """Merge completed historical suites and current statuses, without duplicates."""
    records = {}
    for root in roots:
        root = Path(root)
        if not root.exists(): continue
        for path in sorted(root.rglob('experiment_status.json')):
            run = path.parent
            # Current suites have a detailed plan/status, including pending rows.
            plan = run / 'plan.json'
            if plan.exists():
                states = json.loads(path.read_text(encoding='utf-8-sig'))
                for case in json.loads(plan.read_text(encoding='utf-8-sig')):
                    name = case['name']; state = states.get(name, {'status': 'PENDING'})
                    records[str(run), name] = record(run, name, run/'experiments'/name, state['status'], state.get('error',''))
                if (run/'ensemble_records.json').exists():
                    for row in json.loads((run/'ensemble_records.json').read_text()):
                        records[str(run),row['experiment']]=row
                continue
            metrics = run / 'comparison/metrics.json'
            if not metrics.exists(): continue
            summary = json.loads(metrics.read_text(encoding='utf-8-sig'))
            for name in summary['experiments']:
                folder = run/'stages'/name
                if not folder.exists(): folder = run/'comparison'/name
                row = record(run, name, folder)
                # Combined historical metrics live in the comparison aggregate.
                if not row['test_pooled_f1']:
                    m = summary['experiments'][name]
                    row.update(val_mean_language_f1=m['val']['mean_language_macro_f1'],
                               test_pooled_f1=m['test']['pooled']['macro_f1'], test_accuracy=m['test']['pooled']['accuracy'])
                    for lang in ('en','it','nl'): row[lang+'_f1']=m['test']['per_language'].get(lang,{}).get('macro_f1','')
                    for label in ('individual','group'): row[label+'_f1']=m['test']['pooled']['classes'][label]['f1']
                    cm=m['test']['pooled']['confusion_matrix_gold_rows']
                    row.update(individual_to_group=cm[0][1], group_to_individual=cm[1][0])
                records[str(run), name] = row
    # Also register older backbone runs and FP32 reference checkpoints.
    seen_dirs={str(Path(r['artifact_dir'])) for r in records.values()}
    for root in roots:
        root=Path(root)
        if not root.exists():continue
        for path in sorted(root.rglob('metrics.json')):
            folder=path.parent
            if str(folder) in seen_dirs or str(folder.parent) in seen_dirs:continue
            if 'oof' in str(folder).lower():continue  # Fold holdouts are TRAIN, not benchmark TEST.
            if any(str(Path(row['artifact_dir']))==str(folder) for row in records.values()):continue
            m=json.loads(path.read_text(encoding='utf-8-sig'))
            run=next((p for p in folder.parents if (p/'manifest.json').exists()),folder.parent)
            if 'optimized_soft_vote' in m:
                for name in ('train_majority_baseline','hard_majority_vote','equal_soft_vote','optimized_soft_vote'):
                    if name in m:
                        val=m.get('selection',{}).get('validation_metrics') if name=='optimized_soft_vote' else None
                        records[str(run),'ensemble/'+name]=aggregate_record(run,'ensemble/'+name,folder,m[name],val)
            if 'strategies' in m:
                for name,metrics in m['strategies'].items():
                    records[str(run),'combined/'+name]=aggregate_record(run,'combined/'+name,folder,metrics['test'],metrics['val'])
                if 'validation_selected_system_test' in m:
                    records[str(run),'validation_selected_system']=aggregate_record(run,'validation_selected_system',folder,m['validation_selected_system_test'])
            if 'val' not in m or 'test' not in m or 'pooled' not in m['test']:continue
            name=str(folder.relative_to(run))
            row=record(run,name,folder)
            if folder.name=='deberta':row=record(run,name,folder.parent)
            records[str(run),name]=row
    result = [records[k] for k in sorted(records)]
    write_csv(output, result)
    return result
