"""CPU-safe dataset controls, grouped OOF, replay and optional reviewed evidence."""
import hashlib
import json
import random
from pathlib import Path
from collections import Counter,defaultdict


def group_folds(rows,k=3,seed=42):
    groups=defaultdict(list)
    for row in rows:
        groups[(row["language"],row["title"],row["description"])].append(row)
    assignments={};totals=[Counter() for _ in range(k)]
    rng=random.Random(seed)
    grouped=list(groups.items());rng.shuffle(grouped)
    grouped.sort(key=lambda item:-len(item[1]))
    for context,members in grouped:
        counts=Counter((r["language"],r["label"]) for r in members)
        index=min(range(k),key=lambda i:(sum(totals[i][c] for c in counts),sum(totals[i].values()),i))
        for r in members:assignments[r["id"]]=index
        totals[index].update(counts)
    return assignments


def balanced_language_subset(rows,n,seed=42):
    rng=random.Random(seed);groups=defaultdict(list)
    for row in rows:groups[row["language"]].append(row)
    result=[]
    for i,lang in enumerate(sorted(groups)):
        members=groups[lang][:];rng.shuffle(members)
        count=n//len(groups)+int(i<n%len(groups))
        if count>len(members):raise ValueError("Insufficient rows for size control")
        result.extend(members[:count])
    return result


def add_replay(features,rows,cfg):
    ids=set(cfg.get("replay_hard_ids",[]))
    if not ids:return features
    if not ids<={r["id"] for r in rows}:raise ValueError("Replay IDs must be in this training split")
    candidates=[x for x in features if rows[x["row"]]["id"] in ids]
    random.Random(cfg["seed"]).shuffle(candidates)
    # At most one additional copy/window, <=25% of resulting training windows.
    return features+candidates[:len(features)//3]


def attach_evidence(features,path):
    annotations={}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():continue
        a=json.loads(line)
        if not a.get("reviewed") or a.get("source_split")!="train":raise ValueError("Reviewed TRAIN evidence required")
        key=(a["row_index"],a["window_index"])
        if key in annotations:raise ValueError("Duplicate evidence annotation")
        annotations[key]=a
    occurrences=Counter();seen=set()
    for x in features:
        key=(x["row"],occurrences[x["row"]]);occurrences[x["row"]]+=1
        if key not in annotations:continue
        a=annotations[key];ids=x["encoding"]["input_ids"]
        expected=hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        if a["input_ids_sha256"]!=expected or len(a["labels"])!=len(ids) or not set(a["labels"])<={-100,0,1}:
            raise ValueError("Evidence token hash/length/labels mismatch")
        x["aux_labels"]=a["labels"];seen.add(key)
    if seen!=set(annotations):raise ValueError("Evidence annotation does not match training windows")


def supervised_contrastive(embeddings,labels,temperature=.2):
    import torch
    import torch.nn.functional as F
    z=F.normalize(embeddings,dim=-1)
    logits=z@z.T/temperature
    diagonal=torch.eye(len(labels),dtype=torch.bool,device=labels.device)
    positives=(labels[:,None]==labels[None,:]) & ~diagonal
    valid=positives.sum(1)>0
    if not valid.any():return embeddings.sum()*0
    logits=logits.masked_fill(diagonal,-1e4)
    logp=logits-logits.logsumexp(dim=1,keepdim=True)
    per_anchor=-(logp*positives).sum(1)/positives.sum(1).clamp(min=1)
    return per_anchor[valid].mean()
