"""Fixed-epoch OOF detectors. No outer-fold early stopping or VAL/TEST access."""
import argparse
import gc
import json
import math
import os
import random
from pathlib import Path
from scope_audit.core import aggregate,verify
from scope_ensemble.core import LABELS,digest,read_jsonl,save
from scope_ensemble.train import encode_rows


def train_fold(run,cfg,key,fold):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from transformers import AutoConfig,AutoModelForSequenceClassification,AutoTokenizer,get_linear_schedule_with_warmup
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('GPU workload must run inside a Slurm allocation')
    folder=run/'detectors'/key/f'fold_{fold}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'completed.json').exists():
        done=json.loads((folder/'completed.json').read_text(encoding='utf-8'))
        if digest(folder/'heldout.json')!=done['sha256']:raise ValueError('Completed detector output changed')
        print(f'[resume] {key} fold={fold}',flush=True);return
    rows=read_jsonl(run/'train.jsonl')
    train=[r for r in rows if r['fold']!=fold];held=[r for r in rows if r['fold']==fold]
    assert not {r['group_id'] for r in train}&{r['group_id'] for r in held}
    seed=cfg['seed']+fold;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    spec=cfg['model_specs'][key];cache=os.environ['HF_HUB_CACHE']
    tokenizer=AutoTokenizer.from_pretrained(spec['id'],revision=spec['revision'],cache_dir=cache,use_fast=key!='deberta')
    mc=AutoConfig.from_pretrained(spec['id'],revision=spec['revision'],cache_dir=cache)
    mc.num_labels=2;mc.id2label=dict(enumerate(LABELS));mc.label2id={s:i for i,s in enumerate(LABELS)}
    if mc.model_type=='modernbert':mc.reference_compile=False
    model=AutoModelForSequenceClassification.from_pretrained(spec['id'],revision=spec['revision'],cache_dir=cache,config=mc,attn_implementation='eager')
    model.gradient_checkpointing_enable();model.to('cuda')
    encoded,stats=encode_rows(train,tokenizer,cfg);hold_features,hold_stats=encode_rows(held,tokenizer,cfg)
    save(folder/'tokenization.json',dict(train=stats,heldout=hold_stats))
    save(folder/'provenance.json',dict(model=spec,seed=seed,heldout_fold=fold,
        train_ids=[r['id'] for r in train],heldout_ids=[r['id'] for r in held],
        checkpoint_selection='Fixed final epoch; no selection using held-out labels',
        loss='Unweighted binary softmax CE; inverse window count per row; no scope class weighting',
        torch=torch.__version__,gpu=torch.cuda.get_device_name(0)))
    def collate(items):
        batch=tokenizer.pad([x['encoding'] for x in items],padding=True,return_tensors='pt')
        return ({k:v.to('cuda') for k,v in batch.items()},
                torch.tensor([x['label'] for x in items],device='cuda'),
                torch.tensor([x['weight'] for x in items],device='cuda'),[x['row'] for x in items])
    loader=DataLoader(encoded,batch_size=cfg['batch_size'],shuffle=True,collate_fn=collate)
    inference=DataLoader(hold_features,batch_size=cfg['batch_size'],shuffle=False,collate_fn=collate)
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler=torch.amp.GradScaler('cuda',enabled=dtype==torch.float16)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    accum=cfg['gradient_accumulation'];steps=math.ceil(len(loader)/accum)*cfg['epochs']
    scheduler=get_linear_schedule_with_warmup(optimizer,int(steps*cfg['warmup_fraction']),steps)
    histories=[[] for _ in held]
    for epoch in range(cfg['epochs']):
        model.train();optimizer.zero_grad(set_to_none=True);loss_sum=0.
        for batch_index,(batch,labels,weights,_) in enumerate(loader):
            # Exact accumulation count for the final, possibly short group.
            group_start=(batch_index//accum)*accum
            group_batches=min(accum,len(loader)-group_start)
            with torch.autocast('cuda',dtype=dtype):
                logits=model(**batch).logits
                loss=(F.cross_entropy(logits.float(),labels,reduction='none')*weights).mean()*len(encoded)/len(train)
            loss_sum+=loss.item();scaler.scale(loss/group_batches).backward()
            if (batch_index+1)%accum==0 or batch_index+1==len(loader):
                scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                previous=scaler.get_scale();scaler.step(optimizer);scaler.update()
                if scaler.get_scale()>=previous:scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        model.eval();sums=[0.]*len(held);counts=[0]*len(held)
        with torch.inference_mode():
            for batch,_,_,indices in inference:
                with torch.autocast('cuda',dtype=dtype):logits=model(**batch).logits
                probabilities=torch.softmax(logits.float(),dim=-1)[:,1].tolist()
                for i,p in zip(indices,probabilities):sums[i]+=p;counts[i]+=1
        for i in range(len(held)):histories[i].append(sums[i]/counts[i])
        save(folder/'progress.json',dict(epoch=epoch+1,mean_training_loss=loss_sum/len(loader),heldout_rows=len(held)))
        print(f'[OOF] {key} fold={fold} epoch={epoch+1}/{cfg["epochs"]} held={len(held)}',flush=True)
    save(folder/'heldout.json',[dict(id=r['id'],p_group_epochs=h) for r,h in zip(held,histories)])
    save(folder/'completed.json',dict(sha256=digest(folder/'heldout.json')))
    # Detectors are disposable; keep probabilities/provenance, not multi-GB weights.
    del model,optimizer,scheduler,scaler,loader,inference;gc.collect();torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    cfg=verify(a.run)
    from api_teacher.cli import lock_run
    with lock_run(a.run):
        for key in cfg['models']:
            for fold in range(cfg['folds']):train_fold(a.run,cfg,key,fold)
        aggregate(a.run)
    print('[scope audit] COMPLETE; suspects ranked, no rows deleted',flush=True)


if __name__=='__main__':main()
