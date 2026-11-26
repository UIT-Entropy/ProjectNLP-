"""Reproduce the user's exact CoT prompt in a separate three-model run."""
import argparse
import json
import math
import os
import re
import uuid
from pathlib import Path
from . import v2
from api_teacher.core import append, dataset, read_events, save, sha
from api_teacher.cli import lock_run

TEMPLATE=Path(__file__).resolve().parents[2]/'prompts/bedrock/v2/cot_user_exact.txt'

def render(row):
    text=TEMPLATE.read_text(encoding='utf-8')
    # Substitute only template positions, never placeholders embedded in user text.
    return re.sub(r'<(TITLE|DESCRIPTION|COMMENT)>',lambda m:row[m[1].lower()],text)

def payload(row,max_tokens):
    return {'messages':[{'role':'user','content':[{'text':render(row)}]}],
            'inferenceConfig':{'maxTokens':max_tokens,'temperature':0.0}}

def prepare(args):
    if args.run.exists():raise ValueError('Run exists; resume instead of overwriting')
    rows,hashes=dataset('archive','test');catalog=json.loads((v2.HERE/'catalog.json').read_text())
    cases=[{'name':key+'_cot_user_exact','model':spec['display'],'model_id':spec['model_id'],
            'mode':'cot','input_price':spec['input'],'output_price':spec['output']} for key,spec in catalog['models'].items()]
    args.run.mkdir(parents=True)
    save(args.run/'inputs.json',rows);save(args.run/'plan.json',cases)
    save(args.run/'config.json',{'region':args.region,'price_region':catalog['pricing_region'],
        'max_output_tokens':args.max_output_tokens,'temperature':0.,'split':'test','n':len(rows),
        'prompt_version':'user_exact_cot','transport':'single user message, no extra system prompt',
        'prompt_sha256':sha(TEMPLATE.read_bytes()),'internal_reasoning':'provider default',
        'note':'Different prompt from v2 Direct; this is prompt reproduction, not an output-only ablation. Test already observed.'})
    save(args.run/'prompts.json',{'cot':TEMPLATE.read_text(encoding='utf-8')})
    (args.run/'prompt.txt').write_bytes(TEMPLATE.read_bytes())
    estimates=[]
    for c in cases:
        tokens=sum(len(render(r))//3+64 for r in rows)
        estimates.append({'experiment':c['name'],'estimated_usd':(tokens*c['input_price']+len(rows)*3000*c['output_price'])/1e6})
    save(args.run/'cost_estimate.json',{'experiments':estimates,'total_estimated_usd':sum(r['estimated_usd'] for r in estimates),
        'note':'Heuristic input counts and 3000 output tokens/row; not a billing quote'})
    files=list(v2.HERE.glob('*.py'))+[TEMPLATE,v2.HERE/'catalog.json',Path('src/api_teacher/core.py'),Path('src/api_teacher/cli.py'),Path('src/api_teacher/prompt.py'),Path('src/api_teacher/providers.py'),Path('src/baseline/labels.py'),Path('src/baseline/metrics.py')]+list(args.run.glob('*.json'))+[args.run/'prompt.txt']
    save(args.run/'manifest.json',{'hashes':{**hashes,**{str(p):sha(p.read_bytes()) for p in files}}})
    v2.records(args.run);print(f'Prepared exact user CoT: 3 models x {len(rows)} rows; zero requests')

def execute(args):
    v2.verify(args.run)
    if not math.isfinite(args.max_usd) or args.max_usd<=0:raise ValueError('Positive finite budget required')
    cfg=json.loads((args.run/'config.json').read_text());rows=json.loads((args.run/'inputs.json').read_text(encoding='utf-8'))
    cases=json.loads((args.run/'plan.json').read_text());count=0
    with lock_run(args.run):
        spent,_=v2.records(args.run)
        for c in cases:
            if args.experiment and c['name']!=args.experiment:continue
            folder=args.run/'experiments'/c['name'];attempted={e['id'] for e in read_events(folder/'events.jsonl')}
            for row in rows:
                if row['id'] in attempted:continue
                if args.max_requests is not None and count>=args.max_requests:return
                body=payload(row,cfg['max_output_tokens'])
                reserve=((len(json.dumps(body,ensure_ascii=False).encode())+2048)*c['input_price']+cfg['max_output_tokens']*c['output_price'])/1e6
                if cfg['region']!=cfg['price_region']:reserve*=2
                if spent+reserve>args.max_usd:print('Budget stop');return
                attempt=uuid.uuid4().hex
                append(folder/'events.jsonl',{'event':'started','id':row['id'],'attempt':attempt,'reserved_usd':reserve})
                try:
                    raw=v2.request(cfg['region'],c,body);u=raw.get('usage') or {};cost=None
                    if 'inputTokens' in u and 'outputTokens' in u:
                        cost=(u['inputTokens']*c['input_price']+u['outputTokens']*c['output_price'])/1e6
                    append(folder/'events.jsonl',{'event':'response','id':row['id'],'attempt':attempt,'raw':raw,'cost_usd':cost})
                except Exception as exc:
                    append(folder/'events.jsonl',{'event':'error','id':row['id'],'attempt':attempt,'error':str(exc) if isinstance(exc,RuntimeError) else type(exc).__name__})
                    v2.records(args.run);raise RuntimeError('Request failed; no automatic retry') from None
                count+=1;spent,result=v2.records(args.run)
                progress=next(r for r in result if r['experiment']==c['name'])
                print(f"{c['name']} {progress['attempted']}/{len(rows)} valid={progress['valid']} cost_estimate=${spent:.4f}",flush=True)

def main():
    v2.load_env()
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','evaluate'])
    p.add_argument('--run',type=Path,default=Path('runs/bedrock_bench/cot_user_exact_test_v1'))
    p.add_argument('--region',default=os.environ.get('AWS_REGION','ap-southeast-2'))
    p.add_argument('--max-output-tokens',type=int,default=4096);p.add_argument('--max-usd',type=float,default=0)
    p.add_argument('--max-requests',type=int);p.add_argument('--experiment');args=p.parse_args()
    if not 1<=args.max_output_tokens<=8192:p.error('Output cap must be 1..8192')
    if args.max_requests is not None and args.max_requests<=0:p.error('Positive request limit required')
    if args.action=='prepare':prepare(args)
    elif args.action=='run':execute(args)
    else:v2.verify(args.run);v2.records(args.run)

if __name__=='__main__':main()
