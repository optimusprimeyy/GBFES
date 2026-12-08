"""Read-only compatible A geometry; new D caches with native-order identity."""
import gc,json,time
import numpy as np
from flint import fmpq
from pyod.models.lof import LOF
from certified_order import exact,normalize_exact,local_A
from neighborhood import reference_plan
from native import ResourceLimit,kernel_memory
from common import OUT,SOURCE_A,GiB,sha,array_sha,save

def local_native(data,geometry,indices,extra=1):
    start=time.perf_counter();plans=reference_plan(data,geometry,indices,extra);largest=max(len(r['reference']) for r in plans)
    if 32*largest**2+32*len(geometry['distance'])**2+64*data.size+GiB>32*GiB:raise ResourceLimit('LOF reference workspace exceeds32GiB')
    raw=np.zeros(len(data));values=[fmpq(0)]*len(data);stats=[]
    for plan in plans:
        q,ref=plan['query'],plan['reference'];n=len(ref);k=min(8,n-1)
        st=dict(group=plan['group'],identifier=plan['identifier'],n_query=len(q),n_reference=n,effective_k=k,
            query_order_sha256=plan['query_sha256'],reference_order_sha256=plan['reference_order_sha256'],
            neighbor_groups=plan['neighbor_groups'],neighbor_identifiers=plan['neighbor_identifiers'],neighbor_distances=plan['neighbor_distances'])
        if n==1:st.update(raw_reference_max=0.,singleton_reference=True)
        else:
            allraw=LOF(n_neighbors=k,n_jobs=1).fit(data[ref]).decision_scores_
            if not np.isfinite(allraw).all() or allraw.max()<=0:raise ValueError('invalid reference LOF maximum')
            # Native query-prefix invariance is checked by reference_plan.
            nq=len(q);raw[q]=allraw[:nq];maximum=exact(float(allraw.max()))
            for i,v in zip(q,allraw[:nq]):values[i]=exact(v)/maximum
            st.update(raw_reference_max=float(allraw.max()),raw_query_min=float(allraw[:nq].min()),raw_query_max=float(allraw[:nq].max()),
                query_max_smaller_than_reference_max=bool(allraw[:nq].max()<allraw.max()))
        stats.append(st)
    local=normalize_exact(values)
    if extra==0 and local!=local_A(raw,geometry['group_ids']):raise AssertionError('zero-reference regression')
    return dict(raw=raw,local=local,groups=stats,largest_reference=largest,seconds=time.perf_counter()-start)

class ReadOnlyNative:
    def __init__(self,dataset,seed,input_sha,version):
        self.dataset=dataset;self.seed=seed;self.key=f'{dataset}__{seed}';self.input_sha=input_sha;self.version=version
        self.source_version=json.loads((OUT/'evidence/A_source_code_versions.json').read_text())['fingerprint']

    def native(self,data,phase):
        if phase not in ['fit','test']:raise ValueError('invalid outer phase')
        root=SOURCE_A/'cache';stem=f'{phase}__L8_k8'
        pp=root/'partitions'/self.key/(stem+'.npz');pm=json.loads(pp.with_suffix('.json').read_text())
        expected=dict(input_sha=self.input_sha,features_sha=array_sha(data),L=8,phase=phase,phase_seed=self.seed+(10000 if phase=='fit' else 20000),version=self.source_version)
        if pm['fingerprint']!=expected or sha(pp)!=pm['sha256']:raise ValueError('A native partition incompatible')
        gp=root/'geometries'/self.key/(stem+'.npz');gm=json.loads(gp.with_suffix('.json').read_text())
        if gm['fingerprint']!=dict(partition_sha=pm['sha256'],version=self.source_version,distance='original',merge='repaired_accepted_edges') or sha(gp)!=gm['sha256']:raise ValueError('A native geometry incompatible')
        lp=root/'locals'/self.key/(stem+'.npz');lm=json.loads(lp.with_suffix('.json').read_text())
        expected=dict(geometry_sha=gm['sha256'],features_sha=array_sha(data),L=8,k=8,version=self.source_version,local='A',native_row_order='original_ball_concatenation')
        if lm['fingerprint']!=expected or sha(lp)!=lm['sha256']:raise ValueError('A native local incompatible')
        with np.load(gp) as z:geom={k:z[k] for k in z.files}
        with np.load(lp) as z:raw=z['raw_lof'].copy();unmerged=z['unmerged_raw_lof'].copy()
        source=dict(phase=phase,partition=dict(file=str(pp),sha256=pm['sha256']),geometry=dict(file=str(gp),sha256=gm['sha256']),local=dict(file=str(lp),sha256=lm['sha256']),
            source_registry=self.source_version,new_registry=self.version,old_fingerprint_rewritten=False,input_sha256=self.input_sha,features_sha256=array_sha(data),native_order_unchanged=True)
        return geom,dict(raw=raw,unmerged_raw=unmerged,merged=local_A(raw,geom['group_ids']),unmerged=local_A(unmerged,geom['membership'])),source

    def local(self,data,geom,indices,phase,mode='merged'):
        if mode not in ['merged','unmerged']:raise ValueError('local mode')
        modified=geom if mode=='merged' else dict(geom,group_ids=geom['membership'])
        fp=dict(input_sha256=self.input_sha,feature_sha256=array_sha(data),membership_sha256=array_sha(geom['membership']),
            group_ids_sha256=array_sha(modified['group_ids']),indices_sha256=array_sha(indices),phase=phase,local_mode=mode,extra_groups=1,L=8,k=8,
            order='frozen_native_query_then_nearest1_block',normalization='entire_union_max_then_global_minmax_A',version=self.version)
        path=OUT/'cache/local'/self.key/f'{phase}__D__{mode}.npz';meta=path.with_suffix('.json')
        if path.exists() or meta.exists():
            if not path.exists() or not meta.exists():raise ValueError('partial cache retained')
            record=json.loads(meta.read_text())
            if record['fingerprint']!=fp or sha(path)!=record['sha256']:raise ValueError('D local cache mismatch')
            with np.load(path) as z:raw=z['raw_lof'].copy();local=[fmpq(v) for v in z['local_q'].tolist()]
            return dict(raw=raw,local=local,largest_reference=record['largest_reference'],seconds=record['seconds'],groups=record['groups'])
        r=local_native(data,modified,indices);path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,raw_lof=r['raw'],local_q=np.asarray([str(v) for v in r['local']]),original_indices=indices)
        save(meta,dict(fingerprint=fp,sha256=sha(path),groups=r['groups'],largest_reference=r['largest_reference'],seconds=r['seconds']))
        return r

def census(dataset,seed,registry):
    from sklearn.preprocessing import MinMaxScaler
    from common import load_input,peak_rss
    data,inp=load_input(dataset,seed);scaler=MinMaxScaler().fit(data['train_x']);cache=ReadOnlyNative(dataset,seed,inp,registry['fingerprint']);rows=[]
    for phase,features in [('fit',scaler.transform(data['train_x'])),('test',scaler.transform(data['test_x']))]:
        geom,old,source=cache.native(features,phase);m=len(geom['distance'])
        for mode in ['merged','unmerged']:
            gg=geom if mode=='merged' else dict(geom,group_ids=geom['membership']);plans=reference_plan(features,gg,data['train_indices' if phase=='fit' else 'test_indices'],1)
            largest=max(len(r['reference']) for r in plans);guard=kernel_memory(m,len(features),largest)
            # Full entropy kernel and LOF are not simultaneous; the accepted
            # single-task guard remains deliberately conservative.
            lof=32*largest**2+32*m*m+64*features.size+GiB
            rows.append(dict(phase=phase,local_mode=mode,n_samples=len(features),n_features=features.shape[1],n_balls=m,n_groups=len(plans),largest_reference=largest,
                total_reference_rows=sum(len(v['reference']) for v in plans),kernel_guard_GiB=guard/GiB,LOF_guard_GiB=lof/GiB,geometry_source=source['geometry']))
        del geom,old,features;gc.collect()
    maximum=max(max(r['kernel_guard_GiB'],r['LOF_guard_GiB']) for r in rows)
    # Actual prior calibration RSS upper envelope: measured<150bytes*m^2
    # plus native arrays; 1.5x margin, a further 1GiB, and complete LOF bound.
    reserve=max(2*GiB,max(1.5*(160*r['n_balls']**2+GiB)+GiB for r in rows),max(r['LOF_guard_GiB']*GiB for r in rows))
    result=dict(dataset=dataset,seed=seed,rows=rows,resource_feasible=maximum<=32,reservation_bytes=int(reserve),maximum_single_task_guard_GiB=maximum,
        source_cache_verified=True,labels_used=False,AUC_computed=False,test_scale_estimated=False,native_peak_rss_bytes=peak_rss(),registry_fingerprint=registry['fingerprint'])
    save(OUT/'checks/preflight'/f'{dataset}__{seed}.json',result);return result
