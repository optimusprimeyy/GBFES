"""Isolated final-D diagnostics. Accepted entropy/ranking and geometry are unchanged."""
import gc,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from flint import fmpq
from pyod.models.lof import LOF
from sklearn.preprocessing import MinMaxScaler
from common import OUT,GiB,sha,array_sha,save,write_csv,load_input,peak_rss
from certified_order import exact,normalize_exact,auc_fraction
from bandwidth_contract import fit_scale,frozen_bandwidth
from native import CertifiedEngine,ResourceLimit
from outer_cache import ReadOnlyNative
from neighborhood import reference_plan
from variants import partition
from accepted_structures import original

SOURCE_D=OUT.parent/'GBFES_D_outer82_20261027'

def source_parameters(dataset,seed):
    return json.loads((SOURCE_D/'tasks'/f'{dataset}__{seed}'/'D/selected_parameters.json').read_text())

def get_reused(data,dataset,seed,input_sha,phase,registry):
    cache=ReadOnlyNative(dataset,seed,input_sha,registry)
    geometry,old,source=cache.native(data['features'],phase)
    path=SOURCE_D/'cache/local'/f'{dataset}__{seed}'/f'{phase}__D__merged.npz'
    meta=json.loads(path.with_suffix('.json').read_text());old_version=json.loads((SOURCE_D/'code_versions.json').read_text())['fingerprint']
    fp=dict(input_sha256=input_sha,feature_sha256=array_sha(data['features']),membership_sha256=array_sha(geometry['membership']),
        group_ids_sha256=array_sha(geometry['group_ids']),indices_sha256=array_sha(data['indices']),phase=phase,local_mode='merged',extra_groups=1,L=8,k=8,
        order='frozen_native_query_then_nearest1_block',normalization='entire_union_max_then_global_minmax_A',version=old_version)
    if meta['fingerprint']!=fp or sha(path)!=meta['sha256']:raise ValueError('frozen final-D local cache incompatible')
    with np.load(path) as z:
        if not np.array_equal(z['original_indices'],data['indices']):raise ValueError('cached sample order changed')
        local=dict(raw=z['raw_lof'].copy(),local=[fmpq(v) for v in z['local_q'].tolist()],groups=meta['groups'],largest_reference=meta['largest_reference'])
    source['D_local']=dict(file=str(path),sha256=meta['sha256'],source_fingerprint=old_version,original_fingerprint_rewritten=False)
    return geometry,local,source

def geometry_fresh(features,seed,L):
    """Exact original loops/order, isolated interface permits only frozen4/8/16."""
    if L not in [4,8,16]:raise ValueError('L outside prespecified linked grid')
    part=partition(features,seed,L);m=len(part['radii'])
    if 128*m*m+64*features.size+GiB>32*GiB:raise ResourceLimit('fresh geometry guard exceeds32GiB')
    balls=[SimpleNamespace(center=part['centers'][i],radius=part['radii'][i]) for i in range(m)]
    distance=np.zeros((m,m))
    for i in range(m):
        for j in range(i+1,m):distance[i,j]=distance[j,i]=original.get_Dist(balls[i].center,balls[j].center,balls[i].radius,balls[j].radius)
    overlap=original.get_Dist_GB(balls,m);mapping=original.merge_GBs(overlap,balls);del overlap
    keys={key:j for j,key in enumerate(sorted(set(mapping.values())))};groups=np.empty(len(features),dtype=np.int64)
    for i in range(m):groups[part['membership']==i]=keys[mapping[i]]
    return dict(distance=distance,membership=part['membership'],group_ids=groups,ball_sizes=part['ball_sizes'])

def extended_local(features,geometry,indices,k):
    """Only requested neighbor upper bound is generalized; native rows never sorted."""
    if k not in [4,8,16]:raise ValueError('k outside prespecified linked grid')
    start=time.perf_counter();plans=reference_plan(features,geometry,indices,1);largest=max(len(r['reference']) for r in plans)
    if 32*largest**2+32*len(geometry['distance'])**2+64*features.size+GiB>32*GiB:raise ResourceLimit('reference LOF guard exceeds32GiB')
    raw=np.zeros(len(features));values=[fmpq(0)]*len(features);stats=[]
    for plan in plans:
        query,ref=plan['query'],plan['reference'];n=len(ref);effective=min(k,n-1)
        st=dict(group=plan['group'],identifier=plan['identifier'],n_query=len(query),n_reference=n,effective_k=effective,requested_k=k,
            query_order_sha256=plan['query_sha256'],reference_order_sha256=plan['reference_order_sha256'],
            neighbor_groups=plan['neighbor_groups'],neighbor_identifiers=plan['neighbor_identifiers'],neighbor_distances=plan['neighbor_distances'])
        if n==1:st.update(raw_reference_max=0.,singleton_reference=True)
        else:
            scores=LOF(n_neighbors=effective,n_jobs=1).fit(features[ref]).decision_scores_
            if not np.isfinite(scores).all() or scores.max()<=0:raise ValueError('invalid LOF reference maximum')
            nq=len(query);raw[query]=scores[:nq];maximum=exact(float(scores.max()))
            for i,v in zip(query,scores[:nq]):values[i]=exact(v)/maximum
            st.update(raw_reference_max=float(scores.max()),raw_query_min=float(scores[:nq].min()),raw_query_max=float(scores[:nq].max()),query_max_smaller_than_reference_max=bool(scores[:nq].max()<scores.max()))
        stats.append(st)
    return dict(raw=raw,local=normalize_exact(values),groups=stats,largest_reference=largest,seconds=time.perf_counter()-start)

def score(geometry,local,bandwidth,alpha,reference=False,values=False):
    engine=CertifiedEngine(geometry['distance'],bandwidth,len(geometry['membership']),32*GiB,largest_group=local['largest_reference'])
    try:
        pred=engine.rank(geometry['membership'],local['local'],alpha,values)
        if reference:
            other=CertifiedEngine(geometry['distance'],bandwidth,len(geometry['membership']),32*GiB,mode='reference',largest_group=local['largest_reference'])
            try:
                check=other.rank(geometry['membership'],local['local'],alpha)
                if not np.array_equal(pred['rank_keys'],check['rank_keys']):raise AssertionError('independent literal reference ordering/true ties mismatch')
            finally:del other
        return pred
    finally:del engine;gc.collect()

def save_score(folder,stem,pred,labels,indices,metadata):
    path=folder/(stem+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError('new score already exists')
    keys=pred['rank_keys'];value=auc_fraction(labels,keys)
    np.savez_compressed(path,scores=keys,rank_keys=keys,labels=labels,original_indices=indices,certified_order=True,true_ties_preserved=True)
    record=dict(metadata,status='success',AUC=float(value),AUC_numerator=int(value.p),AUC_denominator=int(value.q),score_file=str(path.relative_to(OUT)),score_sha256=sha(path),rank_sha256=array_sha(keys),
        bits=pred['bits_used'],precision_history=pred['precision_history'],true_rank_classes=len(np.unique(keys)))
    save(path.with_suffix('.json'),record);return record

def validate_scaler(scaler,dataset,seed):
    saved=json.loads((SOURCE_D/'tasks'/f'{dataset}__{seed}'/'scaling.json').read_text())
    for key,value in [('data_min',scaler.data_min_),('data_max',scaler.data_max_),('scale',scaler.scale_),('min',scaler.min_)]:
        if not np.array_equal(value,np.asarray(saved[key])):raise AssertionError('training preprocessing changed')

def input_batch(d,scaler,phase):
    key='train' if phase=='fit' else 'test'
    return dict(features=scaler.transform(d[key+'_x']),indices=d[key+'_indices'])

def fixed_bandwidth_control(dataset,seed,registry):
    start=time.perf_counter();folder=OUT/'tasks'/f'{dataset}__{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():raise FileExistsError('completed task retained')
    d,input_sha=load_input(dataset,seed);scaler=MinMaxScaler().fit(d['train_x']);validate_scaler(scaler,dataset,seed)
    config=json.loads((OUT/'protocol.json').read_text());batch=input_batch(d,scaler,'fit');geometry,local,source=get_reused(batch,dataset,seed,input_sha,'fit',registry)
    save(folder/'configuration.json',dict(dataset=dataset,seed=seed,version=registry,formula='exp(-D^2/sigma)',scope='fixed posthoc exploratory24',local='frozen final-D nearest1/A/L=k8/native',test_used_for_selection=False))
    save(folder/'source_fit.json',source);scale=fit_scale(geometry['distance']);rows=[];keys=[];best=None
    for sigma in config['bandwidth_grid']:
        engine=None
        try:
            engine=CertifiedEngine(geometry['distance'],frozen_bandwidth('fixed',sigma,None),len(batch['features']),32*GiB,largest_group=local['largest_reference'])
            for alpha in config['alpha_grid']:
                tick=time.perf_counter()
                try:
                    pred=engine.rank(geometry['membership'],local['local'],alpha);value=auc_fraction(d['train_y'],pred['rank_keys'])
                    r=dict(dataset=dataset,seed=seed,sigma=sigma,alpha=alpha,status='success',AUC=float(value),AUC_numerator=int(value.p),AUC_denominator=int(value.q),rank_sha256=array_sha(pred['rank_keys']),bits=pred['bits_used'],seconds=time.perf_counter()-tick)
                    if best is None or value>fmpq(best['AUC_numerator'],best['AUC_denominator']):best=r.copy()
                    keys.append(pred['rank_keys'].copy());rows.append(r)
                except Exception as e:rows.append(dict(dataset=dataset,seed=seed,sigma=sigma,alpha=alpha,status='failed',reason=f'{type(e).__name__}: {e}'))
        except Exception as e:
            for alpha in config['alpha_grid']:rows.append(dict(dataset=dataset,seed=seed,sigma=sigma,alpha=alpha,status='failed',reason=f'{type(e).__name__}: {e}'))
        finally:del engine;gc.collect()
    write_csv(folder/'training_candidates.csv',rows);assert len(rows)==180
    if len(keys)!=180:
        save(folder/'failure.json',dict(reason='incomplete180-candidate training search; no test scoring',failed=[r for r in rows if r['status']!='success']));raise RuntimeError('all180training candidates required')
    np.savez_compressed(folder/'all_training_candidate_rank_keys.npz',rank_keys=np.stack(keys));del keys
    best.update(L=8,k=8,extra_groups=1,normalization='A',order='native',parameter='absolute sigma',s_train_diagnostic_only=str(scale),train_scale_used=False,
        selection='first strict exact train AUC maximum, sigma ascending then alpha ascending',test_used_for_selection=False,version=registry)
    save(folder/'selected_parameters.json',best);save(folder/'selection_freeze.json',dict(timestamp_unix=time.time(),selected_parameters_sha256=sha(folder/'selected_parameters.json'),test_AUC_used=False))
    train_pred=score(geometry,local,exact(best['sigma']),best['alpha'],len(geometry['distance'])<=256)
    if array_sha(train_pred['rank_keys'])!=best['rank_sha256']:raise AssertionError('selected candidate fit mismatch')
    fit_result=save_score(folder/'scores','fit',train_pred,d['train_y'],d['train_indices'],dict(dataset=dataset,seed=seed,phase='fit',sigma=best['sigma'],alpha=best['alpha'],method='D_fixed_bandwidth'))
    del geometry,local,batch,train_pred;gc.collect()
    batch=input_batch(d,scaler,'test');geometry,local,source=get_reused(batch,dataset,seed,input_sha,'test',registry);save(folder/'source_test.json',source)
    pred=score(geometry,local,exact(best['sigma']),best['alpha'],len(geometry['distance'])<=256)
    test_result=save_score(folder/'scores','test',pred,d['test_y'],d['test_indices'],dict(dataset=dataset,seed=seed,phase='test',sigma=best['sigma'],alpha=best['alpha'],method='D_fixed_bandwidth'))
    write_csv(folder/'results.csv',[fit_result,test_result]);save(folder/'failures.json',[])
    done=dict(dataset=dataset,seed=seed,status='success',candidate_count=180,version=registry,runtime_seconds=time.perf_counter()-start,peak_rss_bytes=peak_rss(),train_AUC=fit_result['AUC'],test_AUC=test_result['AUC'],new_search=True)
    save(folder/'complete.json',done);return done

def selected_source_score(dataset,seed,phase,section,variant):
    folder=SOURCE_D/'tasks'/f'{dataset}__{seed}'
    import csv
    rows=list(csv.DictReader((folder/'results.csv').open()))
    row=next(r for r in rows if r['phase']==phase and r['section']==section and r['variant']==variant)
    path=folder/row['score_file']
    if sha(path)!=row['score_sha256']:raise ValueError('official score changed')
    with np.load(path) as z:keys=z['rank_keys'].copy()
    return row,keys

def interface_regression():
    """Targeted FULL order+ties regression; no empirical order/neighbor selection."""
    records=[];started=time.perf_counter()
    for dataset in ['zoo_variant1','wpbc_variant1','bands_band_6_variant1','speech']:
      seed=42;d,input_sha=load_input(dataset,seed);scaler=MinMaxScaler().fit(d['train_x']);validate_scaler(scaler,dataset,seed)
      for phase in ['fit','test']:
        batch=input_batch(d,scaler,phase);features=batch['features'];indices=batch['indices']
        frozen,loc,src=get_reused(batch,dataset,seed,input_sha,phase,'isolated_interface_regression')
        fresh=geometry_fresh(features,seed+(10000 if phase=='fit' else 20000),8)
        for k in ['distance','membership','group_ids','ball_sizes']:
            if not np.array_equal(frozen[k],fresh[k]):raise AssertionError('fresh geometry differs at '+k)
        newlocal=extended_local(features,fresh,indices,8)
        if not np.array_equal(loc['raw'],newlocal['raw']) or loc['local']!=newlocal['local']:raise AssertionError('k8 native LOF regression failed')
        for old,new in zip(loc['groups'],newlocal['groups']):
            if any(old[k]!=new[k] for k in old):raise AssertionError('native nearest1 reference/order plan changed')
        params=source_parameters(dataset,seed);scale=fmpq(params['s_train_q'])
        for beta,alpha,section,variant in [(.4,.5,'component','fusion_fixed'),(params['beta'],params['alpha'],'main','full_GBFES')]:
            pred=score(fresh,newlocal,frozen_bandwidth('scaled',beta,str(scale)),alpha,reference=len(fresh['distance'])<=256)
            oldrow,oldkeys=selected_source_score(dataset,seed,phase,section,variant)
            if not np.array_equal(pred['rank_keys'],oldkeys):raise AssertionError('full order or true ties changed')
            labels=d['train_y' if phase=='fit' else 'test_y'];value=auc_fraction(labels,pred['rank_keys'])
            if value!=fmpq(int(oldrow['AUC_numerator']),int(oldrow['AUC_denominator'])):raise AssertionError('source AUC mismatch')
            records.append(dict(dataset=dataset,seed=seed,phase=phase,beta=beta,alpha=alpha,geometry_identical=True,raw_LOF_identical=True,normalization_identical=True,
                reference_plan_and_native_order_identical=True,full_order_and_true_ties_identical=True,AUC_identical=True,reference_checked=len(fresh['distance'])<=256))
        del frozen,fresh,loc,newlocal;gc.collect()
    # k must actually reach the native LOF; singleton and constant rules unchanged.
    from outer_cache import local_native
    rng=np.random.default_rng(8301)
    x=rng.normal(size=(25,3));g=geometry_fresh(x,10042,8);idx=np.arange(len(x));native=local_native(x,g,idx)
    assert np.array_equal(native['raw'],extended_local(x,g,idx,8)['raw'])
    probes=[]
    for k in [4,8,16]:
        loc=extended_local(x,g,idx,k)
        for plan,st in zip(reference_plan(x,g,idx,1),loc['groups']):
            ref=plan['reference'];query=plan['query'];assert st['effective_k']==min(k,len(ref)-1)
            if len(ref)>1:
                expected=LOF(n_neighbors=min(k,len(ref)-1),n_jobs=1).fit(x[ref]).decision_scores_[:len(query)]
                assert np.array_equal(loc['raw'][query],expected)
        probes.append(dict(k=k,raw_sha256=array_sha(loc['raw']),actual_neighbor_counts_checked=True))
    assert len({r['raw_sha256'] for r in probes})>1
    single=dict(distance=np.zeros((1,1)),membership=np.array([0]),group_ids=np.array([0]),ball_sizes=np.array([1]))
    const=extended_local(np.zeros((1,2)),single,np.array([17]),8);assert const['raw'][0]==0 and const['local']==[fmpq(0)]
    repeated=np.zeros((5,2));rg=geometry_fresh(repeated,10042,8);rl=extended_local(repeated,rg,np.arange(5),8)
    assert len(set(rl['local']))==1
    for k in [4,16]:
        pg=geometry_fresh(x,10042,k);pl=extended_local(x,pg,idx,k);s=fit_scale(pg['distance'])
        score(pg,pl,frozen_bandwidth('scaled',.4,str(s)),.5,True)
    result=dict(passed=True,source_regressions=records,k_probes=probes,singleton_zero_checked=True,constant_rule_checked=True,
        linked_L4_16_independent_reference_checked=True,accepted_core_unchanged=True,seconds=time.perf_counter()-started)
    save(OUT/'checks/sensitivity_interface_regression.json',result);return result

def sensitivity(dataset,seed,registry):
    if not json.loads((OUT/'checks/sensitivity_interface_regression.json').read_text())['passed']:raise RuntimeError('interface gate required')
    start=time.perf_counter();folder=OUT/'sensitivity/tasks'/f'{dataset}__{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():raise FileExistsError('sensitivity completion retained')
    d,input_sha=load_input(dataset,seed);scaler=MinMaxScaler().fit(d['train_x']);validate_scaler(scaler,dataset,seed)
    p=json.loads((OUT/'protocol.json').read_text());records=[];failure=[];scales=[]
    for L in [8,4,16]:
        try:
            fitbatch=input_batch(d,scaler,'fit')
            if L==8:g,loc,source=get_reused(fitbatch,dataset,seed,input_sha,'fit',registry)
            else:g=geometry_fresh(fitbatch['features'],seed+10000,L)
            s=fit_scale(g['distance']);nbfit=len(g['distance'])
            if L==8 and s!=fmpq(source_parameters(dataset,seed)['s_train_q']):raise AssertionError('L8 training scale differs')
            save(folder/f'training_scale_L{L}.json',dict(L=L,k=L,s_train_q=str(s),source='outer training only',frozen_before_test=True,n_fit_balls=nbfit,
                input_sha256=input_sha,train_feature_sha256=array_sha(fitbatch['features']),fit_geometry_distance_sha256=array_sha(g['distance']),version=registry))
            del g;gc.collect()
            testbatch=input_batch(d,scaler,'test')
            if L==8:g,loc,source=get_reused(testbatch,dataset,seed,input_sha,'test',registry)
            else:
                g=geometry_fresh(testbatch['features'],seed+20000,L);loc=extended_local(testbatch['features'],g,d['test_indices'],L)
            np.savez_compressed(folder/f'geometry_L{L}.npz',**g)
            np.savez_compressed(folder/f'local_L{L}.npz',raw_LOF=loc['raw'],local_q=np.asarray([str(v) for v in loc['local']]),original_indices=d['test_indices'])
            save(folder/f'local_L{L}.json',dict(L=L,k=L,groups=loc['groups'],largest_reference=loc['largest_reference'],version=registry,input_sha256=input_sha,
                test_feature_sha256=array_sha(testbatch['features']),geometry_sha256=sha(folder/f'geometry_L{L}.npz'),local_sha256=sha(folder/f'local_L{L}.npz')))
            scales.append(dict(dataset=dataset,seed=seed,L=L,k=L,s_train_q=str(s),n_fit_balls=nbfit,n_test_balls=len(g['distance']),largest_reference=loc['largest_reference']))
            betas=p['bandwidth_grid'] if L==8 else [.4]
            for beta in betas:
                engine=None
                try:
                    engine=CertifiedEngine(g['distance'],frozen_bandwidth('scaled',beta,str(s)),len(d['test_y']),32*GiB,largest_group=loc['largest_reference'])
                    alphas=p['alpha_grid'] if L==8 and beta==.4 else [.5]
                    for alpha in alphas:
                        tick=time.perf_counter()
                        try:
                            pred=engine.rank(g['membership'],loc['local'],alpha)
                            if L==8 and beta==.4 and alpha==.5:
                                oldrow,oldkeys=selected_source_score(dataset,seed,'test','component','fusion_fixed')
                                if not np.array_equal(pred['rank_keys'],oldkeys):raise AssertionError('L8 fixed point full ordering/ties mismatch')
                            stem=f'L{L}__beta{beta:.2f}__alpha{alpha:.1f}'
                            rec=save_score(folder/'scores',stem,pred,d['test_y'],d['test_indices'],dict(dataset=dataset,seed=seed,L=L,k=L,beta=beta,alpha=alpha,s_train_q=str(s),
                                effective_bandwidth_q=str(frozen_bandwidth('scaled',beta,str(s))),version=registry,phase='outer_test_fixed_descriptive',seconds=time.perf_counter()-tick,
                                train_scale_frozen=True,test_labels_used_for_selection=False,L8_common_regression_checked=L==8 and beta==.4 and alpha==.5))
                            records.append(rec)
                        except Exception as error:
                            failure.append(dict(dataset=dataset,seed=seed,L=L,k=L,beta=beta,alpha=alpha,reason=f'{type(error).__name__}: {error}'))
                except Exception as error:failure.append(dict(dataset=dataset,seed=seed,L=L,beta=beta,phase='kernel',reason=f'{type(error).__name__}: {error}'))
                finally:del engine;gc.collect()
            del g,loc,fitbatch,testbatch;gc.collect()
        except Exception as error:failure.append(dict(dataset=dataset,seed=seed,L=L,phase='structure_or_scale',reason=f'{type(error).__name__}: {error}'))
    write_csv(folder/'results.csv',records);write_csv(folder/'scales.csv',scales);save(folder/'failures.json',failure)
    result=dict(dataset=dataset,seed=seed,version=registry,status='success' if len(records)==30 and not failure else 'incomplete',expected_unique_points=30,
        completed_unique_points=len(records),failure_count=len(failure),runtime_seconds=time.perf_counter()-start,peak_rss_bytes=peak_rss())
    save(folder/'complete.json',result);return result
