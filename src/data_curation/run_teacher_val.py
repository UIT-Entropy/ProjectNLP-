"""Frozen, resumable AWS teacher run on validation only; no subtype metadata."""
import argparse
import json
import math
import re
import uuid
from pathlib import Path

from api_teacher.core import append, dataset, read_events, save, sha
from api_teacher.cli import lock_run
from bedrock_bench import v2 as common
from teacher_benchmark.identity import normalize_identities

ROOT = Path(__file__).resolve().parents[2]
PROMPT = ROOT/'prompts/teacher/deepseek_faq_v1.txt'
RUN = ROOT/'runs/teacher_benchmark/deepseek_val_faq_v1'


def render(row, prompt):
    return re.sub(r'<(TITLE|DESCRIPTION|COMMENT)>', lambda m: row[m[1].lower()], prompt)


def prepare(run):
    if run.exists(): raise ValueError('Run already exists; use run to resume')
    rows, hashes = dataset(ROOT/'archive', 'val')
    catalog_path = ROOT/'src/bedrock_bench/catalog.json'
    catalog = json.loads(catalog_path.read_text(encoding='utf-8'))
    model = catalog['models']['deepseek_v32']
    prompt = PROMPT.read_text(encoding='utf-8')
    run.mkdir(parents=True)
    cfg = dict(protocol='faq_text_only_v1', split='val', n=len(rows), region='ap-southeast-2',
               filter='stereotype=yes and hate-only', temperature=0, max_output_tokens=4096,
               prompt_sha256=sha(prompt.encode()), pricing_verified_on=catalog['verified_on'],
               note='Recorded catalog estimates, not AWS invoice; no subtype/gold target in requests')
    case = dict(name='deepseek_v32_cot', model=model['display'], model_id=model['model_id'], mode='cot',
                input_price=model['input'], output_price=model['output'])
    save(run/'config.json', cfg); save(run/'inputs.json', rows); save(run/'plan.json', [case])
    (run/'prompt.txt').write_text(prompt, encoding='utf-8')
    inp = sum(len(render(r,prompt))//3+64 for r in rows)
    save(run/'cost_estimate.json', dict(input_tokens_proxy=inp, assumed_output_tokens=len(rows)*512,
        estimated_usd=(inp*model['input']+len(rows)*512*model['output'])/1e6,
        note='Token proxy, recorded catalog rates; actual reasoning/output usage may differ'))
    sources=[Path(__file__), PROMPT, catalog_path, ROOT/'src/bedrock_bench/v2.py', ROOT/'src/api_teacher/core.py',
             ROOT/'src/api_teacher/cli.py', ROOT/'src/teacher_benchmark/identity.py', ROOT/'src/baseline/metrics.py', ROOT/'src/baseline/labels.py']
    frozen=sources+list(run.glob('*.json'))+[run/'prompt.txt']
    save(run/'manifest.json', {'hashes':{**hashes, **{str(p):sha(p.read_bytes()) for p in frozen}}})
    common.records(run, identity_normalizer=normalize_identities)
    print(f'Prepared {len(rows)} VAL samples; no API calls', flush=True)


def execute(args):
    common.verify(args.run)
    if not math.isfinite(args.max_usd) or args.max_usd<=0: raise ValueError('Positive finite budget required')
    cfg=json.loads((args.run/'config.json').read_text(encoding='utf-8'))
    rows=json.loads((args.run/'inputs.json').read_text(encoding='utf-8'))
    case=json.loads((args.run/'plan.json').read_text(encoding='utf-8'))[0]
    prompt=(args.run/'prompt.txt').read_text(encoding='utf-8')
    with lock_run(args.run):
        spent,_=common.records(args.run, identity_normalizer=normalize_identities)
        ledger=args.run/'experiments'/case['name']/'events.jsonl'
        attempted={e['id'] for e in read_events(ledger)}
        count=0
        for row in rows:
            if row['id'] in attempted:continue
            if args.max_requests is not None and count>=args.max_requests:return
            body={'messages':[{'role':'user','content':[{'text':render(row,prompt)}]}],
                  'inferenceConfig':{'maxTokens':cfg['max_output_tokens'],'temperature':cfg['temperature']}}
            reserve=((len(json.dumps(body,ensure_ascii=False).encode())+2048)*case['input_price']+cfg['max_output_tokens']*case['output_price'])/1e6
            if spent+reserve>args.max_usd:print('Estimated budget reached',flush=True);return
            attempt=uuid.uuid4().hex
            append(ledger,dict(event='started',id=row['id'],attempt=attempt,reserved_usd=reserve))
            try:
                raw=common.request(cfg['region'],case,body)
                usage=raw.get('usage') or {};cost=None
                if 'inputTokens' in usage and 'outputTokens' in usage:
                    cost=(usage['inputTokens']*case['input_price']+usage['outputTokens']*case['output_price'])/1e6
                append(ledger,dict(event='response',id=row['id'],attempt=attempt,raw=raw,cost_usd=cost))
            except Exception as exc:
                append(ledger,dict(event='error',id=row['id'],attempt=attempt,error=type(exc).__name__))
                common.records(args.run,identity_normalizer=normalize_identities)
                raise RuntimeError('API failed; stopped without automatic retry. Inspect sanitized ledger.') from None
            spent,result=common.records(args.run,identity_normalizer=normalize_identities)
            progress=result[0];count+=1
            print(f"VAL {progress['attempted']}/{len(rows)} valid={progress['valid']} scope_F1={progress['progress_scope_f1']:.4f} identity_micro={progress['progress_identity_micro_f1']:.4f} EM={progress['progress_exact_match']:.4f} estimated_usd={spent:.4f}",flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','run','report'))
    p.add_argument('--run',type=Path,default=RUN);p.add_argument('--max-usd',type=float,default=5)
    p.add_argument('--max-requests',type=int);args=p.parse_args()
    if args.max_requests is not None and args.max_requests<=0:p.error('max-requests must be positive')
    common.load_env()
    if args.action=='prepare':prepare(args.run)
    elif args.action=='run':execute(args)
    else:common.verify(args.run);common.records(args.run,identity_normalizer=normalize_identities)


if __name__=='__main__':main()
