import csv,hashlib,json,os,resource,time
from pathlib import Path
import numpy as np
from flint import fmpq

OUT=Path(__file__).resolve().parents[1]
PRIOR=OUT.parent/'GBFES_bandwidth_Lk_internal_20261026_v2'
SOURCE_A=OUT.parent/'GBFES_stable_bandwidth_outer82_20261026'
GiB=2**30


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def array_sha(value):
    a=np.ascontiguousarray(value)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def canonical_sha(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    def convert(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,fmpq):return str(v)
        raise TypeError(type(v))
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=convert)+'\n');temp.replace(path)


def write_csv(path,rows,fields=None):
    if fields is None:fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def registry():
    value=dict(code=[dict(file=str(p.relative_to(OUT)),sha256=sha(p)) for p in sorted((OUT/'code').rglob('*.py'))],
        protocol_sha256=sha(OUT/'protocol.json'),environment_sha256=sha(OUT/'environment.json'),
        manifest_sha256=sha(OUT/'dataset_manifest.csv'),inputs_registry_sha256=sha(OUT/'evidence/input_sources.json'))
    value['fingerprint']=canonical_sha(value)
    return value


def verify_registry():
    expected=json.loads((OUT/'code_versions.json').read_text())
    if registry()!=expected:raise ValueError('frozen scientific code/protocol/environment/manifest changed')
    return expected


def load_input(dataset,seed):
    protocol=json.loads((OUT/'protocol.json').read_text())
    if dataset not in protocol['datasets'] or seed not in protocol['seeds']:raise ValueError('outside frozen outer82 cohort')
    p=OUT/'inputs'/f'{dataset}__{seed}.npz'
    records=json.loads((OUT/'evidence/input_sources.json').read_text())
    record=next(r for r in records if r['dataset']==dataset and r['seed']==seed)
    if sha(p)!=record['input_sha256']:raise ValueError('input bytes differ from frozen source')
    with np.load(p) as z:data={k:z[k] for k in z.files}
    if np.intersect1d(data['train_indices'],data['test_indices']).size:raise ValueError('outer index overlap')
    return data,sha(p)


def peak_rss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024


def address_space_limit():
    resource.setrlimit(resource.RLIMIT_AS,(36*GiB,36*GiB))
