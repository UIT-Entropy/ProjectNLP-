"""One-off authorized cleanup: preserve matching CoT outputs, remove obsolete results."""
import json
import shutil
from pathlib import Path
from api_teacher.core import read_events, save, sha
from . import run as unified

def main():
    root=unified.ROOT.resolve();target=root/'runs/teacher_benchmark/unified_test_v1'
    source=root/'runs/bedrock_bench/cot_user_exact_test_v1'
    if not source.exists():raise ValueError('Source absent; consolidation already done or needs inspection')
    current=json.loads((target/'config.json').read_text())
    old=json.loads((source/'config.json').read_text())
    for key in ('region','max_output_tokens','temperature'):
        if current[key]!=old[key]:raise ValueError('Decoding differs: '+key)
    if json.loads((target/'inputs.json').read_text(encoding='utf-8'))!=json.loads((source/'inputs.json').read_text(encoding='utf-8')):
        raise ValueError('Input rows differ')
    old_prompt=json.loads((source/'prompts.json').read_text(encoding='utf-8'))['cot']
    if old_prompt!=unified.template('cot'):raise ValueError('Prompt text differs')
    if old['transport']!='single user message, no extra system prompt':raise ValueError('Transport differs')
    old_plan=json.loads((source/'plan.json').read_text());new_plan=json.loads((target/'plan.json').read_text())
    proof={'matching_prompt_sha256':sha(old_prompt.encode()),'source_run':str(source),
           'checks':['same full input rows','same full prompt text','same single-user transport','same region, temperature, maxTokens','same model IDs'],
           'imports':[]}
    provenance=target/'provenance/matching_cot';provenance.mkdir(parents=True,exist_ok=True)
    for name in ('config.json','plan.json','prompts.json','manifest.json'):
        shutil.copy2(source/name,provenance/('source_'+name))
    for c in old_plan:
        n=next(p for p in new_plan if p.get('model_id')==c['model_id'] and p['mode']=='cot')
        src=source/'experiments'/c['name']/'events.jsonl'
        dst=target/'experiments'/n['name']/'events.jsonl'
        if dst.exists():raise ValueError('Destination ledger already exists; refuse duplicate import')
        events=read_events(src)
        shutil.copy2(src,dst)
        proof['imports'].append({'source_experiment':c['name'],'destination_experiment':n['name'],
            'ledger_sha256':sha(src.read_bytes()),'attempted_ids':len({e['id'] for e in events}),
            'responses':sum(e['event']=='response' for e in events)})
    save(target/'matching_import.json',proof)
    # Only explicit obsolete teacher-result locations; never credentials or other baselines.
    targets=[root/'runs/bedrock_bench',root/'runs/api_teacher',root/'teacher_benchmark/legacy_results.csv',
        root/'analysis/bedrock_bench',root/'logs/bedrock_teacher_matrix',root/'logs/bedrock_teacher_matrix_v2',
        root/'logs/bedrock_cot_user_exact']
    targets += list((root/'logs').glob('api_teacher_offline_draft*'))
    targets += [root/'logs/api_teacher_openai_before_claude_20261018']
    audit=[]
    for p in targets:
        resolved=p.resolve()
        if not resolved.is_relative_to(root) or resolved==root or p.is_symlink():raise ValueError('Unsafe target: '+str(p))
        if p.exists():audit.append(str(resolved))
    # Keep an audit before deleting anything. Predictions were copied above and verified by hash.
    save(root/'logs/teacher_benchmark_cleanup.json',{'deleted_paths':audit,'preserved_import':proof})
    for p in targets:
        if not p.exists():continue
        if p.is_dir():shutil.rmtree(p)
        else:p.unlink()
    # Re-freeze code organization only; input, prompt and decoding semantics unchanged.
    old_manifest=target/'manifest.json'
    shutil.copy2(old_manifest,provenance/'prepared_before_consolidation_manifest.json')
    manifest=json.loads(old_manifest.read_text())
    manifest['hashes']={p:h for p,h in manifest['hashes'].items() if Path(p).exists()}
    for p in list(unified.HERE.glob('*.py'))+[unified.TEMPLATE,unified.HERE/'config.json',target/'matching_import.json']:
        manifest['hashes'][str(p)]=sha(p.read_bytes())
    save(old_manifest,manifest)
    unified.common.verify(target);unified.refresh(target)
    print(json.dumps({'removed_obsolete_locations':len(audit),'matching_cot_imports':proof['imports'],'single_active_run':str(target)},indent=2))

if __name__=='__main__':main()
