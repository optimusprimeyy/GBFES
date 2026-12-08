"""Frozen query ordering; label-free deterministic reference extensions."""
import json,time
import numpy as np
from flint import fmpq
from pyod.models.lof import LOF
from certified_order import exact,normalize_exact,local_A,encode_order
from variants import raw_local
from native import ResourceLimit,kernel_memory
from common import OUT,PRIOR,GiB,sha,array_sha,save,canonical_sha

def group_rows(geometry):
    membership=geometry['membership'];ids=geometry['group_ids'];ordered={int(g):[] for g in np.unique(ids)}
    ball_ids={int(g):[] for g in np.unique(ids)}
    for b in range(len(geometry['distance'])):
        idx=np.flatnonzero(membership==b)
        if not len(idx):raise ValueError('empty native ball')
        g=int(ids[idx[0]])
        if np.any(ids[idx]!=g):raise ValueError('ball crosses merged groups')
        ordered[g].append(idx);ball_ids[g].append(b)
    rows={g:np.concatenate(v) for g,v in ordered.items()}
    identifiers={g:min(ball_ids[g]) for g in rows}
    return rows,identifiers

def reference_plan(data,geometry,original_indices,extra):
    if extra not in [0,1,2]:raise ValueError('extra outside frozen0,1,2')
    data=np.asarray(data,dtype=float);original_indices=np.asarray(original_indices,dtype=np.int64)
    if data.ndim!=2 or not len(data) or not np.isfinite(data).all() or len(original_indices)!=len(data):raise ValueError('invalid features/indices')
    if len(set(original_indices.tolist()))!=len(data):raise ValueError('original indices must be unique')
    rows,identifiers=group_rows(geometry)
    centers={g:np.mean(data[idx],axis=0) for g,idx in rows.items()}
    if not all(np.isfinite(c).all() for c in centers.values()):raise ValueError('nonfinite group center')
    plans=[]
    for g,query in rows.items():
        ds=[]
        for other in rows:
            if other==g:continue
            distance=float(np.linalg.norm(centers[g]-centers[other]))
            if not np.isfinite(distance):raise ValueError('nonfinite group-center distance')
            ds.append((distance,identifiers[other],other))
        ds.sort();nearest=ds[:extra];seen=set();ref=[]
        for h in [g]+[t[2] for t in nearest]:
            for i in rows[h]:
                oid=int(original_indices[i])
                if oid not in seen:ref.append(int(i));seen.add(oid)
        ref=np.asarray(ref,dtype=np.int64)
        if not np.array_equal(ref[:len(query)],query):raise AssertionError('query native order must be unchanged prefix')
        plans.append(dict(group=g,identifier=identifiers[g],query=query,reference=ref,
            neighbor_groups=[int(t[2]) for t in nearest],neighbor_identifiers=[int(t[1]) for t in nearest],
            neighbor_distances=[t[0] for t in nearest],query_sha256=array_sha(original_indices[query]),
            reference_order_sha256=array_sha(original_indices[ref])))
    return plans

def calculate_local(data,geometry,indices,extra,order_diagnostic=True,budget=32*GiB):
    started=time.perf_counter();plans=reference_plan(data,geometry,indices,extra)
    largest=max(len(p['reference']) for p in plans)
    estimate=32*largest*largest+32*len(geometry['distance'])**2+64*data.size+GiB
    if estimate>budget:raise ResourceLimit(f'LOF union workspace estimate {estimate/GiB:.3f}GiB > task cap; extra={extra},union={largest}')
    raw=np.zeros(len(data));values=[fmpq(0)]*len(data);alternate=[fmpq(0)]*len(data);alt_raw=np.zeros(len(data));stats=[]
    for p in plans:
        q,ref=p['query'],p['reference'];effective=min(8,len(ref)-1)
        base=dict(group=p['group'],identifier=p['identifier'],n_query=len(q),n_reference=len(ref),
            neighbor_groups=p['neighbor_groups'],neighbor_identifiers=p['neighbor_identifiers'],neighbor_distances=p['neighbor_distances'],
            effective_k=effective,query_order_sha256=p['query_sha256'],reference_order_sha256=p['reference_order_sha256'])
        if len(ref)==1:
            base.update(raw_reference_max=0.,raw_query_min=0.,raw_query_max=0.,order_raw_changed=0);stats.append(base);continue
        all_raw=LOF(n_neighbors=effective,n_jobs=1).fit(data[ref]).decision_scores_
        if not np.isfinite(all_raw).all() or all_raw.max()<=0:raise ValueError('invalid reference-union LOF')
        maximum=exact(float(all_raw.max()));nq=len(q);raw[q]=all_raw[:nq]
        for i,v in zip(q,all_raw[:nq]):values[i]=exact(v)/maximum
        base.update(raw_reference_max=float(all_raw.max()),raw_query_min=float(all_raw[:nq].min()),raw_query_max=float(all_raw[:nq].max()),
            query_max_smaller_than_reference_max=bool(all_raw[:nq].max()<all_raw.max()))
        if order_diagnostic:
            sorted_ref=ref[np.argsort(indices[ref],kind='stable')]
            if np.array_equal(ref,sorted_ref):sorted_raw=all_raw
            else:sorted_raw=LOF(n_neighbors=effective,n_jobs=1).fit(data[sorted_ref]).decision_scores_
            if not np.isfinite(sorted_raw).all() or sorted_raw.max()<=0:raise ValueError('invalid order-diagnostic LOF')
            by_index=dict(zip(sorted_ref.tolist(),sorted_raw.tolist()));am=exact(float(sorted_raw.max()))
            for i in q:alternate[i]=exact(by_index[int(i)])/am;alt_raw[i]=by_index[int(i)]
            base['order_raw_changed']=int(np.sum(raw[q]!=alt_raw[q]))
            base['order_max_absolute_raw_difference']=float(np.max(np.abs(raw[q]-alt_raw[q])))
        stats.append(base)
    local=normalize_exact(values)
    if extra==0:
        expected=local_A(raw,geometry['group_ids'])
        if expected!=local:raise AssertionError('zero-reference normalization changed')
    alternate=normalize_exact(alternate) if order_diagnostic else None
    return dict(raw=raw,local=local,alternate_local=alternate,alternate_raw=alt_raw if order_diagnostic else None,
        groups=stats,largest_reference=largest,seconds=time.perf_counter()-started,plan=plans,
        input_order_sensitivity_changed_samples=int(np.sum(raw!=alt_raw)) if order_diagnostic else None)

class InternalCache:
    def __init__(self,dataset,seed,input_sha,version):
        self.dataset=dataset;self.seed=seed;self.key=f'{dataset}__{seed}';self.input_sha=input_sha;self.version=version
        self.prior_version=json.loads((OUT/'evidence/prior_internal_code_versions.json').read_text())['fingerprint']

    def native(self,data,phase):
        if phase not in ['fit','validation']:raise ValueError('outer scoring forbidden')
        root=PRIOR/'cache';stem=f'{phase}__L8'
        pp=root/'partitions'/self.key/(stem+'.npz');pm=json.loads(pp.with_suffix('.json').read_text())
        expected=dict(input_sha=self.input_sha,features_sha=array_sha(data),L=8,phase=phase,
            phase_seed=self.seed+(10000 if phase=='fit' else 20000),version=self.prior_version,kind='partition_no_k_dependency')
        if pm['fingerprint']!=expected or sha(pp)!=pm['sha256']:raise ValueError('prior partition cache incompatible')
        gp=root/'geometries'/self.key/(stem+'.npz');gm=json.loads(gp.with_suffix('.json').read_text())
        if gm['fingerprint']!=dict(partition_sha=pm['sha256'],L=8,version=self.prior_version,kind='original_distance_and_repaired_merge') or sha(gp)!=gm['sha256']:raise ValueError('prior geometry cache incompatible')
        lp=root/'locals'/self.key/(stem+'__k8.npz');lm=json.loads(lp.with_suffix('.json').read_text())
        if lm['fingerprint']!=dict(geometry_sha=gm['sha256'],features_sha=array_sha(data),L=8,k=8,version=self.prior_version,kind='raw_pyod_local_A') or sha(lp)!=lm['sha256']:raise ValueError('prior raw LOF cache incompatible')
        with np.load(gp) as z:geometry={k:z[k] for k in z.files}
        with np.load(lp) as z:raw=z['raw_lof'].copy()
        record=dict(phase=phase,mathematical_compatibility='unchanged input/scaler/native geometry/merge/LOF8/native row order',
            partition=dict(file=str(pp),sha256=pm['sha256']),geometry=dict(file=str(gp),sha256=gm['sha256']),
            local=dict(file=str(lp),sha256=lm['sha256']),source_registry=self.prior_version,new_registry=self.version,
            input_sha256=self.input_sha,features_sha256=array_sha(data),scores_or_parameters_reused=False)
        save(OUT/'cache/reuse'/self.key/(phase+'.json'),record)
        return geometry,raw,record

    def local(self,data,geometry,indices,phase,extra,prior_raw=None):
        folder=OUT/'cache/local'/self.key;folder.mkdir(parents=True,exist_ok=True)
        fp=dict(input_sha=self.input_sha,feature_sha=array_sha(data),membership_sha=array_sha(geometry['membership']),
            groups_sha=array_sha(geometry['group_ids']),indices_sha=array_sha(indices),extra=extra,L=8,k=8,
            version=self.version,native_order='query_native_prefix_then_distance_id_reference_blocks')
        path=folder/f'{phase}__extra{extra}.npz';meta=path.with_suffix('.json')
        if path.exists() or meta.exists():
            if not path.exists() or not meta.exists():raise ValueError('partial local cache retained')
            r=json.loads(meta.read_text())
            if fp!=r['fingerprint'] or sha(path)!=r['sha256']:raise ValueError('local cache mismatch')
            with np.load(path) as z:
                raw=z['raw_lof'];local=[fmpq(v) for v in z['local_q'].tolist()];alt=[fmpq(v) for v in z['alternate_local_q'].tolist()]
            return dict(raw=raw,local=local,alternate_local=alt,groups=r['groups'],largest_reference=r['largest_reference'],seconds=r['seconds']),r
        r=calculate_local(data,geometry,indices,extra)
        if extra==0 and prior_raw is not None:
            if not np.array_equal(r['raw'],prior_raw):raise AssertionError('zero-reference raw LOF differs from frozen cache')
            if r['local']!=local_A(prior_raw,geometry['group_ids']):raise AssertionError('zero-reference exact local differs')
        np.savez_compressed(path,raw_lof=r['raw'],local_q=np.asarray([str(v) for v in r['local']]),
            alternate_local_q=np.asarray([str(v) for v in r['alternate_local']]))
        meta_value=dict(fingerprint=fp,sha256=sha(path),groups=r['groups'],largest_reference=r['largest_reference'],
            seconds=r['seconds'],zero_reference_regression=(extra==0),input_order_sensitivity_changed_samples=r['input_order_sensitivity_changed_samples'])
        save(meta,meta_value);return r,meta_value
