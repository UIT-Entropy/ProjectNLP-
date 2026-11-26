"""Deterministic grouped training folds used by the frozen data export."""
import random
from collections import Counter, defaultdict


def normalize(text):
    return " ".join(text.casefold().split())


def make_folds(rows,k,seed):
    """Union shared contexts AND repeated comments, then greedy group stratification."""
    if k<2:raise ValueError('At least two folds required')
    parent=list(range(len(rows)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):parent[find(a)]=find(b)
    maps=[{},{}]
    for i,r in enumerate(rows):
        keys=[(normalize(r['title']),normalize(r['description'])),normalize(r['comment'])]
        for table,key in zip(maps,keys):
            if key in table:union(i,table[key])
            table[key]=i
    groups=defaultdict(list)
    for i in range(len(rows)):groups[find(i)].append(i)
    groups=list(groups.values())
    if len(groups)<k:raise ValueError('Too few independent context/comment groups')
    strata=sorted({(r['language'],r['label']) for r in rows})
    totals=Counter((r['language'],r['label']) for r in rows)
    sizes=[0]*k;counts=[Counter() for _ in range(k)];assign={}
    # Seed controls deterministic tie order; no gold from VAL/TEST is read.
    rng=random.Random(seed);rng.shuffle(groups);groups.sort(key=len,reverse=True)
    for gid,indices in enumerate(groups):
        hist=Counter((rows[i]['language'],rows[i]['label']) for i in indices)
        def objective(f):
            score=0.
            for s in strata:
                target=totals[s]/k
                for j in range(k):score+=((counts[j][s]+(hist[s] if j==f else 0)-target)/max(target,1))**2
            score+=sum(((sizes[j]+(len(indices) if j==f else 0)-len(rows)/k)/len(rows))**2 for j in range(k))
            return score,sizes[f],f
        fold=min(range(k),key=objective);sizes[fold]+=len(indices);counts[fold].update(hist)
        for i in indices:assign[i]=(fold,gid)
    out=[{**r,'fold':assign[i][0],'group_id':assign[i][1]} for i,r in enumerate(rows)]
    for f in range(k):
        if not any(r['fold']==f for r in out):raise ValueError('Empty held-out fold')
        if {r['label'] for r in out if r['fold']!=f}!={0,1}:raise ValueError('Training fold missing a scope class')
    return out
