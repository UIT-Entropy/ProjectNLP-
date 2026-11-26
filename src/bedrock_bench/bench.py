"""Bedrock Converse benchmark. Offline prepare; separate explicit paid run."""
import argparse
import csv
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from api_teacher.cli import lock_run
from api_teacher.core import append, dataset, read_events, save, sha, user_text
from baseline.labels import IDENTITY_CODES, LABEL_DEFINITIONS
from baseline.metrics import evaluate_targets, parse_target
from api_teacher.prompt import SCHEMA as RATIONALE_SCHEMA

HERE=Path(__file__).resolve().parent
PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts/bedrock/v1/base.txt"
BASE_PROMPT = PROMPT_PATH.read_text(encoding="utf-8")

def output_schema(mode):
    if mode=='structured_rationale':return RATIONALE_SCHEMA
    return {'type':'object','additionalProperties':False,
        'properties':{'scope':{'type':'string','enum':['individual','group']},
        'identities':{'type':'array','items':{'type':'string','enum':list(IDENTITY_CODES)},'minItems':1}},
        'required':['scope','identities']}

def prompt(mode):
    if mode=='direct':
        return BASE_PROMPT+'\nReturn exactly one JSON object with only scope and identities. No explanation.\n'+ '{"scope":"individual or group","identities":["one or more allowed codes"]}'
    return BASE_PROMPT+"""
Return exactly one JSON object with scope, identities, target_text, evidence and justification.
target_text identifies the attacked person/group. evidence is a nonempty list of objects
with source (title, description or comment) and quote copied verbatim from that field.
justification is a concise decision summary, at most three sentences, explaining referent,
specific versus general scope, and identities. Do not provide an extended internal monologue.
No markdown or text outside JSON. Example FORMAT only, not the answer:
{"scope":"individual","identities":["g"],"target_text":"referent",
"evidence":[{"source":"comment","quote":"exact quote"}],"justification":"brief summary"}
"""

def load_env(path=Path('.env')):
    if not path.exists():return
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip() or line.lstrip().startswith('#'):continue
        key,sep,value=line.partition('=')
        if not sep or key.strip() not in ('AWS_BEARER_TOKEN_BEDROCK','AWS_REGION','AWS_DEFAULT_REGION'):continue
        os.environ.setdefault(key.strip(),value.strip().strip('"').strip("'"))

def plan(catalog):
    return [{'name':'qwen7b_lora_direct','model':'Qwen 7B LoRA','mode':'direct','external':True}]+[
        {'name':key+'_'+mode,'model':spec['display'],'model_id':spec['model_id'],'mode':mode,
         'input_price':spec['input'],'output_price':spec['output']}
        for key,spec in catalog['models'].items() for mode in ('direct','structured_rationale')]

def payload(row,case,max_tokens):
    return {'system':[{'text':prompt(case['mode'])}],
        'messages':[{'role':'user','content':[{'text':user_text(row)}]}],
        'inferenceConfig':{'maxTokens':max_tokens,'temperature':0.0}}

def request(region,case,body):
    token=os.environ.get('AWS_BEARER_TOKEN_BEDROCK')
    if not token:raise ValueError('Missing AWS_BEARER_TOKEN_BEDROCK; load local .env')
    if not re.fullmatch(r'[a-z]{2}-[a-z]+-\d',region):raise ValueError('Invalid AWS region')
    model=urllib.parse.quote(case['model_id'],safe='')
    url=f'https://bedrock-runtime.{region}.amazonaws.com/model/{model}/converse'
    req=urllib.request.Request(url,data=json.dumps(body,ensure_ascii=False).encode(),
        headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'},method='POST')
    try:
        with urllib.request.urlopen(req,timeout=240) as response:
            raw=json.loads(response.read().decode('utf-8'))
            raw['_request_id']=response.headers.get('x-amzn-requestid');return raw
    except urllib.error.HTTPError as exc:
        status=exc.code;exc.close()
        # No credentials or provider request/error body in logs.
        raise RuntimeError(f'Bedrock HTTP {status}; check access, region and billing in Console') from None

def parse(raw,row,mode):
    if raw.get('stopReason')!='end_turn':return None,'stop_reason: '+str(raw.get('stopReason')),None
    blocks=raw.get('output',{}).get('message',{}).get('content',[])
    text=''.join(b['text'] for b in blocks if 'text' in b)
    # Uniform cosmetic normalization only; do not repair labels or incomplete JSON.
    text=text.strip()
    if text.startswith('```') and text.endswith('```'):
        first,sep,rest=text.partition('\n')
        if first.lower() in ('```','```json') and sep:text=rest[:-3].strip()
    try:
        obj=json.loads(text)
        expected={'scope','identities'} if mode=='direct' else {'scope','identities','target_text','evidence','justification'}
        if not isinstance(obj,dict) or set(obj)!=expected:raise ValueError('Output keys do not match mode')
        ids=obj['identities']
        if not isinstance(ids,list) or not ids or not all(isinstance(x,str) for x in ids):raise ValueError('Invalid identities')
        if len(ids)!=len(set(ids)) or not set(ids)<=set(IDENTITY_CODES):raise ValueError('Invalid/duplicate identity codes')
        if obj['scope'] not in ('individual','group'):raise ValueError('Invalid scope')
        target=obj['scope']+'_'+','.join(k for k in IDENTITY_CODES if k in ids);parse_target(target)
        rationale_valid=None
        if mode!='direct':
            ev=obj['evidence']
            rationale_valid=bool(isinstance(obj['target_text'],str) and obj['target_text'].strip()
                and isinstance(obj['justification'],str) and obj['justification'].strip()
                and isinstance(ev,list) and ev)
            if rationale_valid:
                rationale_valid=all(isinstance(e,dict) and set(e)=={'source','quote'}
                    and e['source'] in ('title','description','comment') and isinstance(e['quote'],str)
                    and bool(e['quote'].strip()) and e['quote'] in row[e['source']] for e in ev)
        # Grounding is measured separately; it does not erase an otherwise valid target label.
        return {'target':target,'output':obj},None,rationale_valid
    except (ValueError,KeyError,TypeError) as exc:return None,'invalid_output: '+str(exc),None

def verify(run):
    manifest=json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    for path,expected in manifest['hashes'].items():
        if sha(Path(path).read_bytes())!=expected:raise ValueError('Frozen input changed: '+path)

def records(run):
    rows=json.loads((run/'inputs.json').read_text(encoding='utf-8'))
    cases=json.loads((run/'plan.json').read_text(encoding='utf-8'))
    result=[];total_cost=0.
    for case in cases:
        folder=run/'experiments'/case['name'];folder.mkdir(parents=True,exist_ok=True)
        events=read_events(folder/'events.jsonl');latest={};reserved={};usage_cost=0.;in_tokens=out_tokens=0
        for e in events:
            latest[e['id']]=e
            if e['event']=='started':reserved[e['attempt']]=e['reserved_usd']
            if e['event']=='response' and e.get('cost_usd') is not None:
                reserved.pop(e['attempt'],None);usage_cost+=e['cost_usd']
                in_tokens+=e['raw']['usage']['inputTokens'];out_tokens+=e['raw']['usage']['outputTokens']
        preds=[]
        external_path=folder/'external.json'
        external=json.loads(external_path.read_text(encoding='utf-8')) if external_path.exists() else None
        for row in rows:
            e=latest.get(row['id']);p=None;error='not_attempted';grounding=None
            if external is not None:
                target=external['predictions'].get(row['id'])
                try:parse_target(target);p={'target':target,'output':None};error=None
                except ValueError:error='invalid_external_prediction'
            elif e:
                error='uncertain_outcome' if e['event']=='started' else e.get('error','api_error')
                if e['event']=='response':p,error,grounding=parse(e['raw'],row,case['mode'])
            preds.append({'id':row['id'],'language':row['language'],'gold':row['gold'],
                'pred_target':p['target'] if p else None,'status':'valid' if p else error,
                'grounding_valid':grounding,'output':p['output'] if p else None})
        targets=[p['pred_target'] for p in preds];gold=[r['gold'] for r in rows]
        attempted=len(rows) if external is not None else len(latest);valid=sum(t is not None for t in targets)
        status=('WAITING_EXTERNAL' if external is None else 'COMPLETED') if case.get('external') else ('PENDING' if not attempted else 'PARTIAL')
        if not case.get('external') and attempted==len(rows):status='COMPLETED' if valid==len(rows) else 'COMPLETED_WITH_ERRORS'
        metrics={'pooled':evaluate_targets(gold,targets),'per_language':{},'n':len(rows),
            'valid':valid,'attempted':attempted,'usage_estimated_usd':usage_cost,
            'unresolved_reserved_usd':sum(reserved.values()),'status':status,
            'input_tokens':in_tokens,'output_tokens':out_tokens,
            'grounding_valid':sum(p['grounding_valid'] is True for p in preds),
            'note':'All selected rows scored. Partial/missing/refused outputs count as errors. Costs are rate estimates, not the AWS invoice.'}
        for lang in ('en','it','nl'):
            sub=[p for p in preds if p['language']==lang]
            metrics['per_language'][lang]=evaluate_targets([p['gold'] for p in sub],[p['pred_target'] for p in sub])
        save(folder/'predictions.json',preds);save(folder/'metrics.json',metrics)
        with (folder/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['id','language','gold','pred_target','status']);w.writeheader()
            w.writerows({k:p[k] for k in w.fieldnames} for p in preds)
        m=metrics['pooled'];accounted=usage_cost+sum(reserved.values());total_cost+=accounted
        row={'experiment':case['name'],'model':case['model'],'output_mode':case['mode'],'status':status,
            'n':len(rows),'attempted':attempted,'valid':valid,'scope_f1':m['scope_macro_f1'],
            'identity_f1_macro_fixed_9':m['identity_macro_f1_fixed_9'],
            'identity_f1_macro_gold_support':m['identity_macro_f1_gold_support'],
            'identity_f1_micro':m['identity_micro_f1'],'exact_match':m['target_exact_match'],
            'estimated_usage_usd':usage_cost,'budget_accounted_usd':accounted,'input_tokens':in_tokens,'output_tokens':out_tokens}
        result.append(row)
        with (folder/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
    with (run/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    lines=['| Model | Output mode | Scope F1 | Identity F1 (macro fixed 9) | Exact Match | Status |','|---|---|---:|---:|---:|---|']
    for r in result:
        values=[f"{r[k]:.2%}" if r['status']=='COMPLETED' else '—' for k in ('scope_f1','identity_f1_macro_fixed_9','exact_match')]
        lines.append('| '+r['model']+' | '+r['output_mode']+' | '+' | '.join(values)+' | '+r['status']+' |')
    (run/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return total_cost,result

def prepare(args):
    if args.run.exists():raise ValueError('Run exists; do not overwrite')
    catalog=json.loads((HERE/'catalog.json').read_text());rows,hashes=dataset(args.data,'test')
    cfg={'region':args.region,'price_region':catalog['pricing_region'],'max_output_tokens':args.max_output_tokens,
         'temperature':0.,'scope':'396 stereotype=yes hate-only test EN/IT/NL',
         'internal_reasoning':'provider default; direct/structured refer to visible output only',
         'format_policy':'prompt-only JSON, remove one outer markdown fence uniformly; no label repair',
         'price_note':'Sydney Standard rates; estimates only if selected region differs'}
    args.run.mkdir(parents=True);save(args.run/'config.json',cfg);save(args.run/'inputs.json',rows)
    save(args.run/'plan.json',plan(catalog))
    save(args.run/'prompts.json',{m:prompt(m) for m in ('direct','structured_rationale')})
    expected=[]
    for case in plan(catalog)[1:]:
        text=[prompt(case['mode'])+user_text(r) for r in rows]
        inp=sum(len(t)//3+64 for t in text);out=len(rows)*(256 if case['mode']=='direct' else 3000)
        expected.append({'experiment':case['name'],'assumed_input_tokens':inp,'assumed_output_tokens':out,
            'estimated_usd':(inp*case['input_price']+out*case['output_price'])/1e6})
    save(args.run/'cost_estimate.json',{'region':args.region,'price_region':catalog['pricing_region'],
        'n':len(rows),'experiments':expected,'total_estimated_usd':sum(r['estimated_usd'] for r in expected),
        'note':'Token heuristic, no caching, taxes, retries or guarantee. Output count includes reasoning if billed by provider.'})
    files=list(HERE.glob('*.py'))+[HERE/'catalog.json',Path('src/api_teacher/core.py'),Path('src/api_teacher/prompt.py'),Path('src/api_teacher/cli.py'),Path('src/api_teacher/providers.py'),Path('src/baseline/labels.py'),Path('src/baseline/metrics.py')]+list(args.run.glob('*.json'))
    save(args.run/'manifest.json',{'hashes':{**hashes,**{str(p):sha(p.read_bytes()) for p in files}}})
    records(args.run);print(f'Prepared {len(rows)} rows, 7 experiments; zero inference requests')

def execute(args):
    verify(args.run)
    if not math.isfinite(args.max_usd) or args.max_usd<=0:raise ValueError('Positive finite --max-usd required')
    cfg=json.loads((args.run/'config.json').read_text());rows=json.loads((args.run/'inputs.json').read_text(encoding='utf-8'))
    cases=json.loads((args.run/'plan.json').read_text())
    requests=0
    with lock_run(args.run):
        spent,_=records(args.run)
        for case in cases:
            if case.get('external') or (args.experiment and case['name']!=args.experiment):continue
            folder=args.run/'experiments'/case['name'];events=read_events(folder/'events.jsonl')
            attempted={e['id'] for e in events}
            for row in rows:
                if row['id'] in attempted:continue
                if args.max_requests is not None and requests>=args.max_requests:return
                body=payload(row,case,cfg['max_output_tokens'])
                upper_input=len(json.dumps(body,ensure_ascii=False).encode())+2048
                # Extra margin when region pricing isn't confirmed; logged as an estimate.
                margin=1 if cfg['region']==cfg['price_region'] else 2
                reserve=margin*(upper_input*case['input_price']+cfg['max_output_tokens']*case['output_price'])/1e6
                if spent+reserve>args.max_usd:print('Budget stop before next request');return
                attempt=uuid.uuid4().hex
                append(folder/'events.jsonl',{'event':'started','id':row['id'],'attempt':attempt,'reserved_usd':reserve})
                try:
                    raw=request(cfg['region'],case,body);u=raw.get('usage') or {};cost=None
                    if 'inputTokens' in u and 'outputTokens' in u:
                        cost=(u['inputTokens']*case['input_price']+u['outputTokens']*case['output_price'])/1e6
                    append(folder/'events.jsonl',{'event':'response','id':row['id'],'attempt':attempt,'raw':raw,'cost_usd':cost})
                except Exception as exc:
                    append(folder/'events.jsonl',{'event':'error','id':row['id'],'attempt':attempt,'error':str(exc) if isinstance(exc,RuntimeError) else type(exc).__name__})
                    records(args.run);raise RuntimeError('Request failed; inspect ledger, no automatic retry') from None
                requests+=1
                spent,result=records(args.run)
                print(f"{case['name']} {sum(e['event']=='response' for e in read_events(folder/'events.jsonl'))}/{len(rows)} cost_estimate=${spent:.4f}",flush=True)
                time.sleep(.15)

def import_lora(args):
    verify(args.run)
    rows=json.loads((args.run/'inputs.json').read_text(encoding='utf-8'))
    if args.predictions.suffix.lower()=='.csv':
        with args.predictions.open(encoding='utf-8-sig',newline='') as f:source=list(csv.DictReader(f))
    else:source=[json.loads(s) for s in args.predictions.read_text(encoding='utf-8').splitlines() if s.strip()]
    byid={}
    for r in source:
        if r['id'] in byid:raise ValueError('Duplicate external prediction ID')
        byid[r['id']]=r['pred_target']
    if set(byid)!={r['id'] for r in rows}:raise ValueError('External IDs must match all 396 test IDs exactly')
    for r in rows:
        original=next(s for s in source if s['id']==r['id'])
        if 'gold' not in original or parse_target(original['gold'])!=parse_target(r['gold']):raise ValueError('External gold missing/mismatch; verify split')
    with lock_run(args.run):
        target=args.run/'experiments/qwen7b_lora_direct/external.json'
        if target.exists():raise ValueError('External baseline already imported')
        save(target,{'source':str(args.predictions),'sha256':sha(args.predictions.read_bytes()),'predictions':byid})
        records(args.run)

def main():
    load_env()
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','evaluate','import-lora'])
    p.add_argument('--run',type=Path,default=Path('runs/bedrock_bench/teacher_matrix_v1'))
    p.add_argument('--region',default=os.environ.get('AWS_REGION',os.environ.get('AWS_DEFAULT_REGION','us-west-2')))
    p.add_argument('--data',default='archive');p.add_argument('--max-output-tokens',type=int,default=4096)
    p.add_argument('--max-usd',type=float,default=0);p.add_argument('--max-requests',type=int)
    p.add_argument('--experiment');p.add_argument('--predictions',type=Path)
    args=p.parse_args()
    if args.max_output_tokens<=0 or args.max_output_tokens>8192:p.error('max output must be in 1..8192')
    if args.max_requests is not None and args.max_requests<=0:p.error('max requests must be positive')
    if args.action=='prepare':prepare(args)
    elif args.action=='run':execute(args)
    elif args.action=='evaluate':verify(args.run);records(args.run)
    else:
        if not args.predictions:p.error('--predictions is required')
        import_lora(args)

if __name__=='__main__':main()
