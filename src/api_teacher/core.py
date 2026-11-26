import csv
import hashlib
import json
from pathlib import Path
from baseline.labels import IDENTITY_CODES
from baseline.metrics import parse_target, evaluate_targets
from .prompt import SYSTEM_PROMPT, SCHEMA

CATALOG=Path(__file__).with_name('catalog.json')

def sha(value):return hashlib.sha256(value).hexdigest()

def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(path)

def append(path,obj):
    import os
    with Path(path).open('a',encoding='utf-8') as f:
        f.write(json.dumps(obj,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())

def read_events(path):
    if not path.exists():return []
    lines=path.read_text(encoding='utf-8').splitlines();result=[]
    for i,line in enumerate(lines):
        try:result.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f'Corrupted event ledger line {i+1}; inspect before resuming') from exc
    return result

def dataset(root,split='test'):
    rows=[];hashes={}
    for lang in ('en','it','nl'):
        path=Path(root)/f'StereoQueerEval_{lang.upper()}_{split}.tsv';hashes[str(path)]=sha(path.read_bytes())
        with path.open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f,delimiter='\t'):
                if r['stereotype'].strip().lower()!='yes':continue
                if r['hate_speech'] not in ('yes_explicit','yes_implicit'):raise ValueError('Selected row is not hate-only')
                parse_target(r['target'])
                rows.append({'id':r['StereoQueerEval_id'],'language':lang,'title':r['yt_title'],
                    'description':r['yt_description'],'comment':r['yt_comment'],'gold':r['target']})
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate IDs')
    return rows,hashes

def user_text(row):
    # Explicit whitelist: gold, stereotype and existing model predictions never sent.
    return json.dumps({k:row[k] for k in ('language','title','description','comment')},ensure_ascii=False)

def payload(row,model,max_output_tokens):
    return {'model':model,'instructions':SYSTEM_PROMPT,'input':user_text(row),
        'text':{'format':{'type':'json_schema','name':'attacked_target','strict':True,'schema':SCHEMA}},
        'reasoning':{'effort':'none'},'max_output_tokens':max_output_tokens,'store':False}

def token_estimate(row,provider='openai'):
    text=SYSTEM_PROMPT+user_text(row)+json.dumps(SCHEMA,ensure_ascii=False)
    try:
        if provider!='openai':raise ImportError
        import tiktoken
        expected=len(tiktoken.get_encoding('o200k_base').encode(text))+64
        method='o200k_base proxy + 64 overhead; not authoritative server count'
    except ImportError:
        expected=max(1,len(text)//3)+64
        method=('character/3 heuristic + 64 overhead; not a Claude tokenizer count' if provider=='anthropic'
                else 'character/3 heuristic + 64 overhead; install tiktoken for a closer proxy')
    # Byte-level upper proxy plus generous framing reserve, not a provider billing guarantee.
    upper=max(expected,len(text.encode('utf-8'))+1024)
    return expected,upper,method

def cost(input_tokens,output_tokens,price,cached_tokens=0):
    return ((input_tokens-cached_tokens)*price['input']+cached_tokens*price['cached_input']+output_tokens*price['output'])/1e6

def validate(obj,row):
    if not isinstance(obj,dict) or set(obj)!=set(SCHEMA['required']):raise ValueError('Wrong output fields')
    ids=obj['identities']
    if not isinstance(ids,list) or not ids or not all(isinstance(x,str) for x in ids):raise ValueError('Invalid identity list')
    if len(ids)!=len(set(ids)) or not set(ids)<=set(IDENTITY_CODES):raise ValueError('Invalid/duplicate identity codes')
    if not all(isinstance(obj[k],str) and obj[k].strip() for k in ('scope','target_text','justification')):raise ValueError('Empty text field')
    label=obj['scope']+'_'+','.join(k for k in IDENTITY_CODES if k in ids);parse_target(label)
    if not isinstance(obj['evidence'],list) or not obj['evidence']:raise ValueError('Missing evidence')
    for e in obj['evidence']:
        if not isinstance(e,dict) or set(e)!={'source','quote'} or e['source'] not in ('title','description','comment'):raise ValueError('Invalid evidence')
        if not isinstance(e['quote'],str) or not e['quote'].strip() or e['quote'] not in row[e['source']]:raise ValueError('Evidence quote not present in source')
    return label

def response_prediction(raw,row):
    if raw.get('type')=='message':
        stop=raw.get('stop_reason')
        if stop=='refusal':return None,'refusal'
        if stop!='end_turn':return None,'incomplete_response: '+str(stop)
        raw={'status':'completed','output':[{'content':[
            {'type':'output_text','text':b['text']} for b in raw.get('content',[]) if b.get('type')=='text']}]}
    if raw.get('status')!='completed':return None,'incomplete_response'
    chunks=[]
    for item in raw.get('output',[]):
        for content in item.get('content',[]):
            if content.get('type')=='refusal':return None,'refusal'
            if content.get('type')=='output_text':chunks.append(content['text'])
    try:
        obj=json.loads(''.join(chunks));label=validate(obj,row)
        return {'target':label,'annotation':obj},None
    except (ValueError,KeyError,TypeError) as exc:return None,'invalid_output: '+str(exc)

def report(run,rows):
    events=read_events(run/'events.jsonl');latest={}
    # Each start reserves budget; only a recorded response with usage releases its reserve.
    reservations={};bill=0.
    for e in events:
        latest[e['id']]=e
        if e['event']=='started':reservations[e['attempt']]=e['reserved_usd']
        elif e['event']=='response' and e.get('charged_usd') is not None:
            reservations.pop(e['attempt'],None);bill+=e['charged_usd']
    predictions=[]
    for row in rows:
        e=latest.get(row['id']);prediction=None;error='not_attempted'
        if e:
            error='uncertain_request_outcome' if e['event']=='started' else e.get('error','api_error')
            if e['event']=='response':prediction,error=response_prediction(e['raw'],row)
        predictions.append({'id':row['id'],'language':row['language'],'gold':row['gold'],
            'pred_target':prediction['target'] if prediction else None,
            'status':'completed' if prediction else error,'annotation':prediction['annotation'] if prediction else None})
    gold=[r['gold'] for r in rows];pred=[r['pred_target'] for r in predictions]
    metrics={'coverage':{'total':len(rows),'attempted':len(latest),'valid':sum(p is not None for p in pred)},
             'pooled':evaluate_targets(gold,pred),'per_language':{},
             'cost':{'usage_recorded_usd':bill,'unresolved_reserved_usd':sum(reservations.values()),
                     'budget_accounted_usd':bill+sum(reservations.values())},
             'note':'All selected rows scored; missing/refused/invalid outputs count as errors. Partial-run metrics are not final results.'}
    for lang in ('en','it','nl'):
        subset=[p for p in predictions if p['language']==lang]
        metrics['per_language'][lang]=evaluate_targets([p['gold'] for p in subset],[p['pred_target'] for p in subset])
    save(run/'predictions.json',predictions);save(run/'metrics.json',metrics)
    with (run/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','language','gold','pred_target','status']);w.writeheader()
        w.writerows({k:r[k] for k in w.fieldnames} for r in predictions)
    cfg=json.loads((run/'config.json').read_text());m=metrics['pooled']
    result={'experiment':run.name,'model':cfg['model'],'split':cfg['split'],
        'n':len(rows),'valid_predictions':metrics['coverage']['valid'],
        'identity_macro_f1_fixed_9':m['identity_macro_f1_fixed_9'],
        'identity_macro_f1_gold_support':m['identity_macro_f1_gold_support'],
        'identity_micro_f1':m['identity_micro_f1'],'scope_macro_f1':m['scope_macro_f1'],
        'exact_match':m['target_exact_match'],'status':('COMPLETED' if all(p is not None for p in pred) else 'COMPLETED_WITH_ERRORS') if len(latest)==len(rows) else 'PARTIAL',
        'usage_recorded_usd':bill,'budget_accounted_usd':bill+sum(reservations.values())}
    with (run/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result));w.writeheader();w.writerow(result)
    return metrics,latest
