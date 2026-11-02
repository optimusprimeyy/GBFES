"""Final frozen GBFES; current FULL TEST batch supplies its distance scale."""
import gc
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from run_common import OUT,GiB,sha,array_sha
from variants import partition
from accepted_structures import original
from supplement_core import extended_local,geometry_fresh
from bandwidth_contract import fit_scale,frozen_bandwidth
from native import CertifiedEngine,ResourceLimit


def geometry_from_partition(features,part):
    m=len(part['radii'])
    if 128*m*m+64*features.size+GiB>32*GiB:raise ResourceLimit('fresh geometry guard exceeds32GiB')
    balls=[SimpleNamespace(center=part['centers'][i],radius=part['radii'][i]) for i in range(m)]
    distance=np.zeros((m,m))
    for i in range(m):
        for j in range(i+1,m):distance[i,j]=distance[j,i]=original.get_Dist(balls[i].center,balls[j].center,balls[i].radius,balls[j].radius)
    overlap=original.get_Dist_GB(balls,m);mapping=original.merge_GBs(overlap,balls);del overlap
    keys={key:j for j,key in enumerate(sorted(set(mapping.values())))};groups=np.empty(len(features),dtype=np.int64)
    for i in range(m):groups[part['membership']==i]=keys[mapping[i]]
    return dict(distance=distance,membership=part['membership'],group_ids=groups,ball_sizes=part['ball_sizes'])


def prepare(features,indices,dataset,seed):
    path=OUT/'preflight/partitions'/f'{dataset}__{seed}.npz'
    meta=json.loads(path.with_suffix('.json').read_text())
    assert meta['feature_sha256']==array_sha(features) and meta['indices_sha256']==array_sha(indices)
    assert meta['phase_seed']==seed+20000 and meta['L']==8 and sha(path)==meta['partition_sha256']
    with np.load(path) as z:part={k:z[k] for k in z.files}
    geometry=geometry_from_partition(features,part)
    local=extended_local(features,geometry,indices,8)
    scale=fit_scale(geometry['distance'])
    return geometry,local,scale,meta


def engine(geometry,local,scale,beta,reference=False):
    result=CertifiedEngine(geometry['distance'],frozen_bandwidth('scaled',beta,str(scale)),
        len(geometry['membership']),52*GiB,largest_group=local['largest_reference'],mode='reference' if reference else 'model')
    if reference:result._higher('pilot independent literal reference at least320bits')
    return result
