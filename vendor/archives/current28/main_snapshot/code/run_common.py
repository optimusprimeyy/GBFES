"""Frozen run utilities; no historical result files are modified."""
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

OUT=Path(__file__).resolve().parents[1]
BASE=OUT.parent
GiB=2**30
DEEP=('MCM','NeuTraL','Disent','DRL')
METHODS=('LOF','FGAS','WFRDA','MFGAD','MCM','NeuTraL','GBMOD','Disent','DRL','GBDO','MGBOD','GBFES')
for path in (OUT/'runtime/baselines',OUT/'runtime/gbfes'):
    sys.path.insert(0,str(path))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def array_sha(value):
    a=np.ascontiguousarray(value)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    def convert(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,Path):return str(x)
        if isinstance(x,Fraction):return str(x)
        raise TypeError(type(x))
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=convert)+'\n')
    tmp.replace(path)


def read_csv(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))


def write_csv(path,rows,fields=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if fields is None:fields=list(dict.fromkeys(k for r in rows for k in r)) or ['status','reason']
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    tmp.replace(path)


def auc_exact(labels,scores):
    y=np.asarray(labels,dtype=np.int64);s=np.asarray(scores)
    if len(y)!=len(s) or not np.isfinite(s).all() or set(np.unique(y))!={0,1}:raise ValueError('invalid AUC arrays')
    order=np.argsort(s,kind='stable');y,s=y[order],s[order]
    starts=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1];counts=np.diff(np.r_[starts,len(s)])
    positive=np.add.reduceat(y,starts);negative=counts-positive
    numerator=int(np.sum(positive*(2*(np.cumsum(negative)-negative)+negative),dtype=np.int64))
    return Fraction(numerator,2*int(y.sum())*int((y==0).sum()))


def valid_scores(values,n):
    values=np.asarray(values,dtype=float).reshape(-1)
    if len(values)!=n or not np.isfinite(values).all():raise ValueError(f'Expected {n} finite scores; got {len(values)}')
    return values


def registry():
    paths=[]
    for folder in ('code','scripts','runtime'):
        paths += sorted(p for p in (OUT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    for name in ('protocol.json','grids.json','cohorts.json','environment.json','scope_manifest82.csv',
                 'data_registry.json','split_registry.json','evidence/deep_config_sources.json'):
        paths.append(OUT/name)
    paths+=sorted((OUT/'archived_fixed_configs').rglob('*.json'))
    rows=[dict(file=str(p.relative_to(OUT)),sha256=sha(p)) for p in paths]
    value=dict(files=rows)
    value['fingerprint']=hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return value


def verify():
    expected=json.loads((OUT/'code_versions.json').read_text())
    actual=registry()
    if actual!=expected:raise ValueError('frozen run code/configuration/data registry changed')
    return expected


def load_split(dataset,seed):
    dr=json.loads((OUT/'data_registry.json').read_text())[dataset]
    sr=json.loads((OUT/'split_registry.json').read_text())[f'{dataset}__{seed}']
    data_path=OUT/dr['file'];split_path=OUT/sr['file']
    if sha(data_path)!=dr['sha256'] or sha(split_path)!=sr['sha256']:raise ValueError('data/split bytes changed')
    with np.load(data_path) as z:x,y=z['X'].copy(),z['y'].copy()
    with np.load(split_path) as z:train,test=z['train_indices'].copy(),z['test_indices'].copy()
    if np.intersect1d(train,test).size or not np.array_equal(np.sort(np.r_[train,test]),np.arange(len(y))):raise ValueError('split overlap or omission')
    if not np.all(y[train]==0) or len(train)!=int(np.sum(y==0))//2 or set(np.unique(y[test]))!={0,1}:raise ValueError('normal-only split invalid')
    return x,y,train,test,dr,sr


def task_folder(method,dataset,seed):return OUT/'jobs'/method/f'{dataset}__{seed}'


def state(stage,**kwargs):save(OUT/'checks/progress.json',dict(stage=stage,timestamp_unix=time.time(),**kwargs))
