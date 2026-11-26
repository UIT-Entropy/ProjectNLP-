"""One prepare/run/report pipeline for all teacher model x output-mode conditions."""
import argparse
import csv
import json
import math
import os
import re
import uuid
from pathlib import Path

from api_teacher.core import append, dataset, read_events, save, sha
from api_teacher.cli import lock_run
from bedrock_bench import v2 as common
from .identity import normalize_identities

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
TEMPLATE=ROOT/'prompts/teacher/unified_v2.txt'

def prompt_parts():
    text=TEMPLATE.read_text(encoding='utf-8')
    shared,tail=text.split('\nOUTPUT\n',1)
    cot,inputs=tail.split('\nTITLE:\n',1)
    direct='''Return exactly one valid JSON object with only scope and identities.
Do not output an explanation, extra keys, or Markdown fences.
FORMAT EXAMPLE ONLY (not the answer): {"scope":"individual","identities":["b"]}
Allowed scope values: individual, group.
Allowed identity values: l, g, b, t, q, i, a, nb, lgbtqia+.
'''
    return shared,{'direct':direct,'cot':cot},'\nTITLE:\n'+inputs

def template(mode):
    shared,outputs,inputs=prompt_parts()
    if mode not in outputs:raise ValueError('Unknown output mode')
    return shared+'\nOUTPUT\n'+outputs[mode]+inputs

def render(row,mode):
    return re.sub(r'<(TITLE|DESCRIPTION|COMMENT)>',lambda m:row[m[1].lower()],template(mode))

def request_payload(row,case,cfg):
    return {'messages':[{'role':'user','content':[{'text':render(row,case['mode'])}]}],
            'inferenceConfig':{'maxTokens':cfg['max_output_tokens'],'temperature':cfg['temperature']}}

def refresh(run):
    cfg=json.loads((run/'config.json').read_text(encoding='utf-8'))
    if cfg.get('prompt_shared_sha256') != sha(prompt_parts()[0].encode()):
        raise ValueError('Run uses a previous prompt; prepare a fresh run instead of mixing predictions')
    spent,results=common.records(run,identity_normalizer=normalize_identities)
    lines=['# Benchmark StereoQueerEval','',
        '**Một benchmark, một bộ định nghĩa nhãn. Mở file này không tự gọi API.**','',
        'Test: **396 câu** — EN 107, IT 119, NL 170; stereotype=yes, hate-only. Region Sydney.','',
        'Direct và CoT dùng cùng định nghĩa chi tiết và quy tắc đa nhãn zero-shot; chỉ khác phần OUTPUT. CoT tối đa ba câu giải thích ngắn rồi JSON ở dòng cuối.','',
        '| Model | Output mode | Đã thử / tổng | Scope F1 | Identity Macro-F1 | Identity Micro-F1 | Exact Match | Trạng thái |',
        '|---|---|---:|---:|---:|---:|---:|---|']
    for r in results:
        final=r['status'] in ('COMPLETED','COMPLETED_WITH_ERRORS')
        values=[f"{100*float(r[k]):.2f}%" if final else '—' for k in ('scope_f1','identity_f1_macro_fixed_9','identity_f1_micro','exact_match')]
        status='Chờ prediction từ bạn' if r['status']=='WAITING_EXTERNAL' else ('Chưa chạy' if not r['attempted'] else ('Hoàn tất' if final else 'Chưa hoàn tất'))
        lines.append('| '+r['model']+' | '+('CoT' if r['output_mode']=='cot' else 'Direct')+f" | {r['attempted']}/{r['n']} | "+' | '.join(values)+' | '+status+' |')
    lines+=['','Chỉ hiển thị F1 cuối khi chạy đủ câu. Không điền 0 cho phần chưa chạy. Identity Macro-F1 dùng fixed 9; Exact Match yêu cầu đúng scope và toàn bộ identity set.','',
        f'Chi phí đã ghi nhận và reservation chưa rõ trong run: khoảng **{spent:.4f} USD** theo giá catalog; không phải hóa đơn AWS.','',
        '## Những gì được giữ','',
        '- Chỉ giữ prediction có cùng prompt, input, model, region và decoding với protocol hiện tại.',
        '- Prediction từ prompt trước không được trộn vào phiên bản prompt hiện tại.',
        '- Direct cũ và Structured rationale cũ không thuộc protocol hiện tại, không xuất hiện trong bảng.',
        '- Các test đã được xem trong quá trình phát triển; đây là benchmark exploratory.','',
        '## Prompt chung','',
        'Nguồn duy nhất: `prompts/teacher/unified_v2.txt`. Direct thay riêng phần OUTPUT bằng yêu cầu chỉ trả JSON; các định nghĩa và input giữ nguyên.','',
        '```text',TEMPLATE.read_text(encoding='utf-8').rstrip(),'```','',
        '## Khi muốn tiếp tục','',
        'Hiện không tự chạy. Chỉ lệnh run dưới đây mới gọi API và tiêu credit:','',
        '```powershell','E:',r'cd E:\qwen_graph_builder',
        'python -B -m teacher_benchmark.run run --max-usd 25','```','',
        'Cần giữ máy bật/có mạng khi chạy local. Kết quả chi tiết được cập nhật trong `runs/teacher_benchmark/unified_test_v1/`; m chỉ cần xem file BENCHMARK.md này.']
    (ROOT/'BENCHMARK.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return spent,results

def prepare(args):
    if args.run.exists():raise ValueError('Run exists; resume instead of overwriting')
    cfg=json.loads((HERE/'config.json').read_text());cfg['split']=args.split
    rows,data_hashes=dataset(cfg['data'],cfg['split'])
    catalog=json.loads((ROOT/'src/bedrock_bench/catalog.json').read_text())
    if cfg['region']!=catalog['pricing_region']:raise ValueError('Need verified region-specific rates')
    cases=[{'name':'qwen7b_lora_direct','model':'Qwen 7B LoRA','mode':'direct','external':True}]
    cases += [{'name':key+'_'+mode,'model':s['display'],'model_id':s['model_id'],'mode':mode,
        'input_price':s['input'],'output_price':s['output']} for key,s in catalog['models'].items() for mode in cfg['modes']]
    cfg.update(n=len(rows),price_region=catalog['pricing_region'],prompt_shared_sha256=sha(prompt_parts()[0].encode()),
        price_source=catalog['pricing_source'],price_verified_on=catalog['verified_on'])
    args.run.mkdir(parents=True);save(args.run/'config.json',cfg);save(args.run/'inputs.json',rows)
    save(args.run/'plan.json',cases);save(args.run/'prompts.json',{mode:template(mode) for mode in cfg['modes']})
    for mode in cfg['modes']:(args.run/f'prompt_{mode}.txt').write_text(template(mode),encoding='utf-8')
    estimates=[]
    for c in cases[1:]:
        inp=sum(len(render(r,c['mode']))//3+64 for r in rows)
        out=len(rows)*(256 if c['mode']=='direct' else 3000)
        estimates.append({'experiment':c['name'],'input_tokens_proxy':inp,'assumed_output_tokens':out,
            'estimated_usd':(inp*c['input_price']+out*c['output_price'])/1e6})
    save(args.run/'cost_estimate.json',{'experiments':estimates,'total_estimated_usd':sum(r['estimated_usd'] for r in estimates),
        'note':'Heuristic; no token/billing guarantee, no cache discount, excludes tax and legacy runs'})
    sources=list(HERE.glob('*.py'))+[HERE/'config.json',TEMPLATE,ROOT/'src/bedrock_bench/catalog.json',ROOT/'src/bedrock_bench/v2.py',
        ROOT/'src/api_teacher/core.py',ROOT/'src/api_teacher/cli.py',ROOT/'src/api_teacher/prompt.py',ROOT/'src/api_teacher/providers.py',
        ROOT/'src/baseline/labels.py',ROOT/'src/baseline/metrics.py']
    inputs=list(args.run.glob('*.json'))+list(args.run.glob('prompt_*.txt'))
    save(args.run/'manifest.json',{'hashes':{**data_hashes,**{str(p):sha(p.read_bytes()) for p in sources+inputs}}})
    refresh(args.run);print(f'Prepared unified {cfg["split"]}: {len(rows)} rows; 6 API conditions + external LoRA; no requests')

def execute(args):
    common.verify(args.run)
    if not math.isfinite(args.max_usd) or args.max_usd<=0:raise ValueError('Positive finite --max-usd required')
    cfg=json.loads((args.run/'config.json').read_text());rows=json.loads((args.run/'inputs.json').read_text(encoding='utf-8'))
    cases=json.loads((args.run/'plan.json').read_text());count=0
    if args.experiment and args.experiment not in {c['name'] for c in cases if not c.get('external')}:
        raise ValueError('Unknown API experiment')
    with lock_run(args.run):
        spent,_=refresh(args.run)
        for c in cases:
            if c.get('external') or (args.experiment and c['name']!=args.experiment):continue
            folder=args.run/'experiments'/c['name'];attempted={e['id'] for e in read_events(folder/'events.jsonl')}
            for row in rows:
                if row['id'] in attempted:continue
                if args.max_requests is not None and count>=args.max_requests:return
                body=request_payload(row,c,cfg)
                reserve=((len(json.dumps(body,ensure_ascii=False).encode())+2048)*c['input_price']+cfg['max_output_tokens']*c['output_price'])/1e6
                if spent+reserve>args.max_usd:print('Budget stop');return
                attempt=uuid.uuid4().hex
                append(folder/'events.jsonl',{'event':'started','id':row['id'],'attempt':attempt,'reserved_usd':reserve})
                try:
                    raw=common.request(cfg['region'],c,body);u=raw.get('usage') or {};cost=None
                    if 'inputTokens' in u and 'outputTokens' in u:
                        cost=(u['inputTokens']*c['input_price']+u['outputTokens']*c['output_price'])/1e6
                    append(folder/'events.jsonl',{'event':'response','id':row['id'],'attempt':attempt,'raw':raw,'cost_usd':cost})
                except Exception as exc:
                    append(folder/'events.jsonl',{'event':'error','id':row['id'],'attempt':attempt,'error':str(exc) if isinstance(exc,RuntimeError) else type(exc).__name__})
                    refresh(args.run);raise RuntimeError('Request failed; no automatic retry') from None
                count+=1;spent,result=refresh(args.run)
                progress=next(r for r in result if r['experiment']==c['name'])
                print(f"{c['name']} {progress['attempted']}/{len(rows)} valid={progress['valid']} estimated_cost=${spent:.4f}",flush=True)

def legacy_report():
    """Collect historical rows with provenance; never pretend they share one prompt."""
    result=[]
    for run in sorted((ROOT/'runs/bedrock_bench').iterdir()):
        source=run/'results.csv'
        if not source.exists():continue
        cfg=json.loads((run/'config.json').read_text(encoding='utf-8'))
        with source.open(encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                row={**row,'legacy_run':run.name,'prompt_version':cfg.get('prompt_version',run.name),
                    'split':cfg.get('split','test'),'comparable_with_unified':'no: different prompt/protocol',
                    'source_results':str(source.relative_to(ROOT))}
                if row['status'] not in ('COMPLETED','COMPLETED_WITH_ERRORS'):
                    for key in ('scope_f1','identity_f1_macro_fixed_9','identity_f1_macro_gold_support','identity_f1_micro','exact_match'):row[key]=''
                result.append(row)
    target=HERE/'legacy_results.csv'
    fields=list(dict.fromkeys(k for r in result for k in r))
    with target.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(result)
    print(f'Collected {len(result)} legacy rows without merging prompts or running inference')

def main():
    common.load_env()
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','report','import-lora'])
    p.add_argument('--run',type=Path,default=Path('runs/teacher_benchmark/unified_test_v1'))
    p.add_argument('--split',choices=['test','val'],default='test');p.add_argument('--experiment')
    p.add_argument('--max-usd',type=float,default=0);p.add_argument('--max-requests',type=int)
    p.add_argument('--predictions',type=Path);args=p.parse_args()
    if args.max_requests is not None and args.max_requests<=0:p.error('Positive max requests required')
    if args.action=='prepare':prepare(args)
    elif args.action=='run':execute(args)
    elif args.action=='report':common.verify(args.run);refresh(args.run)
    else:
        if not args.predictions:p.error('--predictions required')
        common.import_lora(args)
        refresh(args.run)

if __name__=='__main__':main()
