import argparse
import contextlib
import json
import math
import os
import uuid
from pathlib import Path
from .core import (CATALOG, append, cost, dataset, payload, read_events, report,
                   save, sha, token_estimate)
from .prompt import PROMPT_PATH, SYSTEM_PROMPT, SCHEMA
from .providers import make_client, usage_cost

def estimate(rows,output_tokens=256,max_output_tokens=512):
    counts=[token_estimate(r) for r in rows]
    expected=sum(c[0] for c in counts);upper=sum(c[1] for c in counts)
    catalog=json.loads(CATALOG.read_text());prices={}
    for name,price in catalog['models'].items():
        provider=price.get('provider','openai')
        provider_counts=[token_estimate(r,provider) for r in rows]
        prices[name]={'provider':provider,'input_tokens_proxy':sum(c[0] for c in provider_counts),
            'token_count_method':provider_counts[0][2],
            'expected_standard_usd':cost(sum(c[0] for c in provider_counts),len(rows)*output_tokens,price),
            'conservative_reservation_usd':cost(sum(c[1] for c in provider_counts),len(rows)*max_output_tokens,price)}
    return {'n':len(rows),'by_language':{lang:sum(r['language']==lang for r in rows) for lang in ('en','it','nl')},
        'input_tokens_proxy':expected,'input_tokens_upper_proxy':upper,
        'assumed_output_tokens_per_row':output_tokens,'max_output_tokens':max_output_tokens,
        'token_count_method':counts[0][2], 'price_verified_on':catalog['verified_on'],
        'model_costs':prices,'notes':['Not a billing quote; framing/schema token accounting is approximate.',
        'No cached discount, retries, tools, tax or currency conversion assumed.',
        'Models are cost candidates, not a quality ranking for this dataset.']}

def prepare(args):
    if args.run.exists():raise ValueError('Run exists; use run to resume or choose a new directory')
    rows,hashes=dataset(args.data,args.split)
    prices=json.loads(CATALOG.read_text())['models']
    if args.model not in prices:raise ValueError('Model has no verified price entry; update catalog first')
    args.run.mkdir(parents=True)
    config={'model':args.model,'split':args.split,'max_output_tokens':args.max_output_tokens,
            'price':prices[args.model],'provider':prices[args.model].get('provider','openai'),
            'reasoning_effort':'none','store':False}
    if config['provider']=='anthropic':
        config.pop('store');config.pop('reasoning_effort');config['thinking']='disabled'
    save(args.run/'config.json',config);save(args.run/'inputs.json',rows)
    save(args.run/'prompt.json',{'system':SYSTEM_PROMPT,'schema':SCHEMA})
    save(args.run/'cost_estimate.json',estimate(rows,max_output_tokens=args.max_output_tokens))
    sources=list(Path(__file__).parent.glob('*.py'))+[CATALOG,PROMPT_PATH,Path('src/baseline/labels.py'),Path('src/baseline/metrics.py')]
    files=sources+list(args.run.glob('*.json'))
    save(args.run/'manifest.json',{'hashes':{str(p):sha(p.read_bytes()) for p in files},'data_hashes':hashes})
    report(args.run,rows)
    print(json.dumps({'prepared':str(args.run),'n':len(rows),'network_requests':0}))

def verify(run):
    manifest=json.loads((run/'manifest.json').read_text())
    for path,digest in {**manifest['hashes'],**manifest['data_hashes']}.items():
        if sha(Path(path).read_bytes())!=digest:raise ValueError('Frozen input changed: '+path)

@contextlib.contextmanager
def lock_run(run):
    with (run/'.writer.lock').open('a+b') as f:
        f.seek(0,2)
        if not f.tell():f.write(b'0');f.flush()
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            f.seek(0)
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f,fcntl.LOCK_UN)

def execute(args):
    verify(args.run)
    if not math.isfinite(args.max_usd) or args.max_usd<=0:raise ValueError('Finite positive --max-usd required')
    cfg=json.loads((args.run/'config.json').read_text(encoding='utf-8'));rows=json.loads((args.run/'inputs.json').read_text(encoding='utf-8'))
    provider=cfg.get('provider','openai');client=make_client(provider)
    with lock_run(args.run):
        metrics,latest=report(args.run,rows)
        count=0
        for row in rows:
            if row['id'] in latest:
                # No automatic resend of failures or uncertain outcomes. A new run is explicit.
                continue
            if args.max_requests is not None and count>=args.max_requests:break
            _,upper,_=token_estimate(row,provider)
            reserve=cost(upper,cfg['max_output_tokens'],cfg['price'])
            if metrics['cost']['budget_accounted_usd']+reserve>args.max_usd:
                print('[budget] stopped before next request; resume with a larger cap if needed');break
            attempt=uuid.uuid4().hex
            append(args.run/'events.jsonl',{'event':'started','id':row['id'],'attempt':attempt,'reserved_usd':reserve})
            try:
                raw=client.request(row,cfg)
                charged=usage_cost(raw,cfg['price'],provider)
                append(args.run/'events.jsonl',{'event':'response','id':row['id'],'attempt':attempt,
                    'charged_usd':charged,'raw':raw})
            except Exception as exc:
                # Do not log credentials or provider error bodies. Reserve remains accounted.
                append(args.run/'events.jsonl',{'event':'error','id':row['id'],'attempt':attempt,
                    'error':type(exc).__name__,'http_status':getattr(exc,'status_code',None)})
                report(args.run,rows)
                raise RuntimeError('API request failed; details in ledger. No automatic retry.') from None
            metrics,latest=report(args.run,rows);count+=1
            print(f"[progress] attempted={len(latest)}/{len(rows)} valid={metrics['coverage']['valid']} recorded_usd={metrics['cost']['usage_recorded_usd']:.4f}",flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['estimate','prepare','run','evaluate'])
    p.add_argument('--data',default='archive');p.add_argument('--split',choices=['train','val','test'],default='test')
    p.add_argument('--model',default='claude-sonnet-4-6')
    p.add_argument('--run',type=Path,default=Path('runs/api_teacher/claude_sonnet46_test_v1'))
    p.add_argument('--max-output-tokens',type=int,default=512)
    p.add_argument('--max-usd',type=float,default=0.)
    p.add_argument('--max-requests',type=int)
    p.add_argument('--output',type=Path,default=Path('src/api_teacher/cost_estimate_test.json'))
    args=p.parse_args()
    if args.max_output_tokens<=0 or (args.max_requests is not None and args.max_requests<=0):p.error('Positive token/request limits required')
    if args.action=='estimate':
        rows,_=dataset(args.data,args.split);result=estimate(rows,max_output_tokens=args.max_output_tokens)
        save(args.output,result);print(json.dumps(result,indent=2))
    elif args.action=='prepare':prepare(args)
    elif args.action=='run':execute(args)
    else:
        verify(args.run);rows=json.loads((args.run/'inputs.json').read_text(encoding='utf-8'));report(args.run,rows)

if __name__=='__main__':main()
