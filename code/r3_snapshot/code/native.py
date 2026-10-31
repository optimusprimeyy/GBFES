"""Original geometry and row order, fixed L=k=8; bounded certified engine."""
import gc,json,math,time
from types import SimpleNamespace,MethodType
import numpy as np
from certified_order import OrderEngine,ExactGeometry,local_A
from variants import partition,raw_local,BoundedDict,bounded_removed_signature
from accepted_structures import original
from common import OUT,GiB,sha,array_sha,save,peak_rss


class ResourceLimit(RuntimeError):pass


def kernel_memory(m,n,largest_group,bits=160):
    # Admission estimate only; precision and ranking are unchanged. This bound
    # keeps the full worst-case native neighbor workspace, even after LOF exits.
    return int((472+2*math.ceil(bits/8))*m*m+32*largest_group*largest_group+32*n+GiB)


def check_kernel_memory(m,n,largest_group,bits,budget):
    value=kernel_memory(m,n,largest_group,bits)
    if value>budget:raise ResourceLimit(f'certified workspace estimate {value/GiB:.3f} GiB exceeds hard task budget {budget/GiB:.3f}; m={m}, largest_group={largest_group}, bits={bits}')
    return value


class CertifiedEngine(OrderEngine):
    def __init__(self,distance,bandwidth,n_samples,budget=32*GiB,mode='model',largest_group=0):
        self.n_samples=n_samples;self.largest_group=largest_group;self.budget=budget
        check_kernel_memory(len(distance),n_samples,largest_group,160,budget)
        super().__init__(distance,bandwidth,mode)
        self.geometry._removed_signature=MethodType(bounded_removed_signature,self.geometry)
        self.geometry._equivalent=BoundedDict()

    def _higher(self,reason):
        super()._higher(reason)
        check_kernel_memory(self.geometry.m,self.n_samples,self.largest_group,self.bits,self.budget)


class NativeCache:
    def __init__(self,dataset,seed,input_sha,version):
        self.key=f'{dataset}__{seed}';self.seed=seed;self.input_sha=input_sha;self.version=version

    def cache(self,kind,phase,fingerprint,builder):
        root=OUT/'cache'/kind/self.key;root.mkdir(parents=True,exist_ok=True)
        path=root/f'{phase}__L8_k8.npz';meta=path.with_suffix('.json')
        if path.exists() or meta.exists():
            if not path.exists() or not meta.exists():raise ValueError('partial native cache retained; explicit recovery required')
            old=json.loads(meta.read_text())
            if old['fingerprint']!=fingerprint or sha(path)!=old['sha256']:raise ValueError('native cache dependency or content mismatch')
            with np.load(path) as z:return {name:z[name] for name in z.files},old
        started=time.perf_counter();arrays,extra=builder()
        np.savez_compressed(path,**arrays)
        record=dict(fingerprint=fingerprint,sha256=sha(path),seconds=time.perf_counter()-started,**extra)
        save(meta,record);return arrays,record

    def get_partition(self,data,phase):
        seed=self.seed+(10000 if phase=='fit' else 20000)
        fp=dict(input_sha=self.input_sha,features_sha=array_sha(data),L=8,phase=phase,phase_seed=seed,version=self.version)
        return self.cache('partitions',phase,fp,lambda:(partition(data,seed,8),{}))

    def get_geometry(self,data,phase):
        part,pmeta=self.get_partition(data,phase);m=len(part['radii'])
        # No Arb kernel is allocated during the geometric census. This separate
        # native bound includes two dense distances and possible Python edges.
        estimate=128*m*m+64*data.size+GiB
        if estimate>32*GiB:raise ResourceLimit(f'native geometry estimate {estimate/GiB:.3f} GiB exceeds32 GiB; m={m}')
        fp=dict(partition_sha=pmeta['sha256'],version=self.version,distance='original',merge='repaired_accepted_edges')
        def build():
            balls=[SimpleNamespace(center=part['centers'][i],radius=part['radii'][i]) for i in range(m)]
            distance=np.zeros((m,m))
            for i in range(m):
                for j in range(i+1,m):distance[i,j]=distance[j,i]=original.get_Dist(balls[i].center,balls[j].center,balls[i].radius,balls[j].radius)
            overlap=original.get_Dist_GB(balls,m);mapping=original.merge_GBs(overlap,balls);del overlap
            keys={key:j for j,key in enumerate(sorted(set(mapping.values())))};groups=np.empty(len(data),dtype=np.int64)
            for i in range(m):groups[part['membership']==i]=keys[mapping[i]]
            return dict(distance=distance,membership=part['membership'],group_ids=groups,ball_sizes=part['ball_sizes']),{}
        return self.cache('geometries',phase,fp,build)

    def get_locals(self,data,phase,geometry,gmeta):
        group_sizes=np.bincount(geometry['group_ids']);largest=int(group_sizes.max())
        estimate=32*largest*largest+32*len(geometry['distance'])**2+64*data.size+GiB
        if estimate>32*GiB:raise ResourceLimit(f'native LOF estimate {estimate/GiB:.3f} GiB exceeds32 GiB; largest_group={largest}')
        fp=dict(geometry_sha=gmeta['sha256'],features_sha=array_sha(data),L=8,k=8,version=self.version,local='A',native_row_order='original_ball_concatenation')
        def build():
            raw,_,stats=raw_local(data,geometry,8)
            unmerged=dict(geometry,group_ids=geometry['membership'])
            separate,_,separate_stats=raw_local(data,unmerged,8)
            return dict(raw_lof=raw,unmerged_raw_lof=separate),dict(groups=stats,unmerged_groups=separate_stats)
        arrays,meta=self.cache('locals',phase,fp,build)
        return dict(merged=local_A(arrays['raw_lof'],geometry['group_ids']),
            unmerged=local_A(arrays['unmerged_raw_lof'],geometry['membership']),raw=arrays['raw_lof'],
            unmerged_raw=arrays['unmerged_raw_lof'],largest_group=largest),meta

    def census(self,data,phase):
        geometry,gmeta=self.get_geometry(data,phase);locals,lmeta=self.get_locals(data,phase,geometry,gmeta)
        m=len(geometry['distance']);sizes=geometry['ball_sizes'];group=locals['largest_group']
        result=dict(phase=phase,n_samples=len(data),n_features=data.shape[1],n_balls=m,largest_group=group,
            singleton_balls=int(np.sum(sizes==1)),balls_below_L=int(np.sum(sizes<8)),
            kernel_guard_GiB=kernel_memory(m,len(data),group)/GiB,native_peak_rss_bytes=peak_rss(),
            geometry_sha=gmeta['sha256'],local_sha=lmeta['sha256'])
        del geometry,locals;gc.collect();return result
