"""Original ball geometry, accepted-edge merge and PyOD LOF; no label input."""
import importlib.util
import random
import sys
import time
from pathlib import Path
import numpy as np
from pyod.models.lof import LOF

BASE=Path(__file__).resolve().parent/'baseline';sys.path.insert(0,str(BASE))
spec=importlib.util.spec_from_file_location('preserved_formal_gbfes',BASE/'GBFES.py')
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)


def raw_local(data,groups,L):
    values=np.zeros(len(data));group_ids=np.full(len(data),-1,dtype=int)
    for i,indices in enumerate(groups):
        indices=np.asarray(indices,dtype=int);group_ids[indices]=i
        if len(indices)<2:continue
        scores=LOF(n_neighbors=min(L,len(indices)-1),n_jobs=1).fit(data[indices]).decision_scores_
        if not np.isfinite(scores).all() or scores.max()<=0:raise ValueError('invalid original PyOD LOF scores')
        values[indices]=scores
    if np.any(group_ids<0):raise ValueError('unassigned local group')
    return values,group_ids


def prepare(data,seed,L=8):
    started=time.perf_counter();random.seed(seed);np.random.seed(seed);data=np.asarray(data,dtype=float)
    if data.ndim!=2 or not len(data) or not np.isfinite(data).all():raise ValueError('invalid feature matrix')
    balls=original.Wrap_class(original.GettingGranularBalls.GettingGranularBalls(data,L))
    raw=[np.asarray(ball.xuhao,dtype=int) for ball in balls]
    membership=np.full(len(data),-1,dtype=int)
    for j,indices in enumerate(raw):membership[indices]=j
    if not np.array_equal(np.sort(np.concatenate(raw)),np.arange(len(data))):raise ValueError('ball partition mismatch')
    distance=np.zeros((len(balls),len(balls)))
    for i in range(len(balls)):
        for j in range(i+1,len(balls)):
            distance[i,j]=distance[j,i]=original.get_Dist(balls[i].center,balls[j].center,balls[i].radius,balls[j].radius)
    mapping=original.merge_GBs(original.get_Dist_GB(balls,len(balls)),balls)
    groups=[np.concatenate([raw[i] for i in range(len(balls)) if mapping[i]==key]) for key in sorted(set(mapping.values()))]
    scores,ids=raw_local(data,groups,L);raw_scores,raw_ids=raw_local(data,raw,L)
    return dict(distance=distance,membership=membership,raw_lof=scores,group_ids=ids,
        unmerged_raw_lof=raw_scores,unmerged_group_ids=raw_ids,n_balls=len(balls),n_groups=len(groups),
        preparation_seconds=time.perf_counter()-started)
