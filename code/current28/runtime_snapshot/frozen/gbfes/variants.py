"""Decoupled native geometry/LOF and exact frozen bandwidth; accepted core intact."""
import gc,hashlib,json,math,random,time
from pathlib import Path
from types import SimpleNamespace,MethodType
from collections import OrderedDict
import numpy as np
from flint import fmpq,ctx
from pyod.models.lof import LOF
from certified_order import OrderEngine,ExactGeometry,exact,local_A
from accepted_structures import original

OUT=Path(__file__).resolve().parents[1]
GiB=2**30


class ResourceLimit(RuntimeError):pass
class UndefinedScale(ValueError):pass


def array_sha(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def object_sha(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def file_sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def memory_estimate(m,n,bits=160):
    return int((800+2*math.ceil(bits/8))*m*m+32*n*n+GiB)


def check_memory(m,n,bits,budget):
    estimate=memory_estimate(m,n,bits)
    if estimate>budget:raise ResourceLimit(f'predicted {estimate/GiB:.3f} GiB exceeds task reservation {budget/GiB:.3f} GiB; m={m}, n={n}, bits={bits}')
    return estimate


class BoundedDict(OrderedDict):
    def __setitem__(self,key,value):
        if key not in self and len(self)>=4096:self.popitem(last=False)
        super().__setitem__(key,value)


def bounded_removed_signature(geometry,j):
    if j not in geometry._removed and len(geometry._removed)>=2:
        geometry._removed.pop(next(iter(geometry._removed)))
    return ExactGeometry._removed_signature(geometry,j)


class CheckedEngine(OrderEngine):
    def __init__(self,distance,bandwidth,n_samples,budget,mode='model'):
        self.n_samples=n_samples;self.budget=budget
        check_memory(len(distance),n_samples,160,budget)
        super().__init__(distance,bandwidth,mode)
        self.geometry._removed_signature=MethodType(bounded_removed_signature,self.geometry)
        self.geometry._equivalent=BoundedDict()

    def _higher(self,reason):
        super()._higher(reason)
        check_memory(self.geometry.m,self.n_samples,self.bits,self.budget)


def partition(data,seed,L):
    if L not in [4,8,16]:raise ValueError('L outside frozen grid')
    random.seed(seed);np.random.seed(seed)
    balls=original.Wrap_class(original.GettingGranularBalls.GettingGranularBalls(data,L))
    membership=np.full(len(data),-1,dtype=np.int64)
    for j,b in enumerate(balls):membership[np.asarray(b.xuhao,dtype=int)]=j
    if np.any(membership<0) or sum(len(b.xuhao) for b in balls)!=len(data):raise ValueError('not a partition')
    return dict(centers=np.asarray([b.center for b in balls]),radii=np.asarray([b.radius for b in balls]),
        membership=membership,ball_sizes=np.bincount(membership,minlength=len(balls)))


def make_geometry(part,data,budget):
    m=len(part['radii']);check_memory(m,len(data),160,budget)
    balls=[SimpleNamespace(center=part['centers'][i],radius=part['radii'][i]) for i in range(m)]
    d=np.zeros((m,m))
    for i in range(m):
        for j in range(i+1,m):d[i,j]=d[j,i]=original.get_Dist(balls[i].center,balls[j].center,balls[i].radius,balls[j].radius)
    overlap=original.get_Dist_GB(balls,m);mapping=original.merge_GBs(overlap,balls);del overlap
    groups=np.empty(len(data),dtype=np.int64)
    keys={key:j for j,key in enumerate(sorted(set(mapping.values())))}
    for i in range(m):groups[part['membership']==i]=keys[mapping[i]]
    return dict(distance=d,membership=part['membership'],group_ids=groups,ball_sizes=part['ball_sizes'])


def raw_local(data,geometry,k):
    if k not in [4,8,16]:raise ValueError('k outside frozen grid')
    groups=geometry['group_ids'];raw=np.zeros(len(data));stats=[]
    ordered={int(group):[] for group in np.unique(groups)}
    for j in range(len(geometry['distance'])):
        members=np.flatnonzero(geometry['membership']==j)
        ordered[int(groups[members[0]])].append(members)
    for group in np.unique(groups):
        # Preserve the actual formal implementation's native LOF row order:
        # concatenate original balls by ball id, retaining each ball's rows.
        # Sorting by original sample id can alter native neighbor tie handling.
        idx=np.concatenate(ordered[int(group)])
        effective=min(k,len(idx)-1)
        if len(idx)>1:
            raw[idx]=LOF(n_neighbors=effective,n_jobs=1).fit(data[idx]).decision_scores_
            if not np.isfinite(raw[idx]).all() or raw[idx].max()<=0:raise ValueError('invalid original PyOD LOF')
        stats.append(dict(group=int(group),n_samples=len(idx),requested_k=k,effective_k=effective,
            raw_max=float(raw[idx].max()),raw_min=float(raw[idx].min())))
    return raw,local_A(raw,groups),stats


def exact_scale(distance):
    # Median over both off-diagonal triangles equals median of the upper
    # triangle because every value occurs twice. Square only after selection:
    # squaring is monotone for strictly positive D; even medians average squares.
    values=distance[np.triu_indices(len(distance),1)]
    positive=np.sort(values[values>0])
    if not len(positive):raise UndefinedScale('no strictly positive off-diagonal GB distance; scaled bandwidth undefined')
    n=len(positive);a=exact(positive[(n-1)//2]);b=exact(positive[n//2])
    return (a*a+b*b)/2


def bandwidth(kind,candidate,scale=None):
    if kind=='A':return exact(candidate)
    if kind!='B' or scale is None or scale<=0:raise UndefinedScale('B requires frozen positive fit scale')
    return exact(candidate)*scale


def distance_diagnostics(distance):
    values=distance[np.triu_indices(len(distance),1)];q=[0,.01,.05,.25,.5,.75,.95,.99,1]
    if not len(values):return dict(offdiagonal_pairs=0,distance_quantiles=None,squared_quantiles=None,zero_fraction=None)
    return dict(offdiagonal_pairs=int(2*len(values)),distance_quantiles=np.quantile(values,q).tolist(),
        squared_quantiles=np.quantile(values*values,q).tolist(),zero_fraction=float(np.mean(values==0)))


def similarity_diagnostics(distance,denominator):
    values=distance[np.triu_indices(len(distance),1)];q=[0,.01,.05,.25,.5,.75,.95,.99,1]
    if not len(values):return dict(similarity_quantiles=None,near_zero_fraction=None,near_one_fraction=None)
    # Float64 previews are descriptive only, never fed into scoring or selection.
    exponent=-(values*values)/float(denominator);r=np.exp(exponent)
    return dict(similarity_quantiles=np.quantile(r,q).tolist(),log_similarity_quantiles=np.quantile(exponent,q).tolist(),
        near_zero_fraction=float(np.mean(r<1e-12)),near_one_fraction=float(np.mean(r>1-1e-12)),
        float64_underflow_fraction=float(np.mean(r==0)))


def global_diagnostics(engine):
    engine._ensure();s=engine.state
    with ctx.workprec(engine.bits):
        raw=np.array([float(v.mid()) for v in s.raw]);g=np.array([float(v.mid()) for v in s.g])
        span=fmpq(0) if s.constant else s.S/((s.m-1)*s.H)
        return dict(raw_span_interval=str(span),raw_span_float_preview=float(span) if s.constant else float(span.mid()),
            raw_quantiles=np.quantile(raw,[0,.01,.05,.25,.5,.75,.95,.99,1]).tolist(),
            normalized_quantiles=np.quantile(g,[0,.01,.05,.25,.5,.75,.95,.99,1]).tolist(),
            global_true_classes=len(set(s.classes)),clipped_count=int(sum(not x for x in s.active)),
            constant_global=s.constant,H_guard=getattr(s,'guard',None),bits=engine.bits),raw,g,np.asarray(s.classes)


class DiskCache:
    def __init__(self,dataset,seed,input_sha,version):
        self.key=f'{dataset}__{seed}';self.seed=seed;self.input_sha=input_sha;self.version=version

    def _cached(self,kind,phase,L,k,fingerprint,build):
        root=OUT/'cache'/kind/self.key;root.mkdir(parents=True,exist_ok=True)
        stem=f'{phase}__L{L}'+(f'__k{k}' if k is not None else '')
        path=root/(stem+'.npz');meta=root/(stem+'.json')
        if path.exists() or meta.exists():
            if not path.exists() or not meta.exists():raise ValueError('partial cache retained; use explicit recovery')
            old=json.loads(meta.read_text())
            if old['fingerprint']!=fingerprint or file_sha(path)!=old['sha256']:raise ValueError('incompatible cache refused')
            with np.load(path) as z:return {name:z[name] for name in z.files},old
        started=time.perf_counter();arrays,extra=build()
        np.savez_compressed(path,**arrays)
        record=dict(fingerprint=fingerprint,sha256=file_sha(path),seconds=time.perf_counter()-started,**extra)
        meta.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
        return arrays,record

    def get_partition(self,data,phase,L):
        seed=self.seed+(10000 if phase=='fit' else 20000)
        fp=dict(input_sha=self.input_sha,features_sha=array_sha(data),L=L,phase=phase,phase_seed=seed,
                version=self.version,kind='partition_no_k_dependency')
        return self._cached('partitions',phase,L,None,fp,lambda:(partition(data,seed,L),{}))

    def get_geometry(self,data,phase,L,budget):
        part,pmeta=self.get_partition(data,phase,L)
        check_memory(len(part['radii']),len(data),160,budget)
        fp=dict(partition_sha=pmeta['sha256'],L=L,version=self.version,kind='original_distance_and_repaired_merge')
        return self._cached('geometries',phase,L,None,fp,lambda:(make_geometry(part,data,budget),{}))

    def get_local(self,data,geometry,gmeta,phase,L,k):
        fp=dict(geometry_sha=gmeta['sha256'],features_sha=array_sha(data),L=L,k=k,version=self.version,kind='raw_pyod_local_A')
        def build():
            raw,_,stats=raw_local(data,geometry,k)
            return dict(raw_lof=raw,group_ids=geometry['group_ids']),dict(groups=stats)
        arrays,meta=self._cached('locals',phase,L,k,fp,build)
        return arrays['raw_lof'],local_A(arrays['raw_lof'],arrays['group_ids']),meta
