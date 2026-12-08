"""Full D outer evaluation. Train-only parameter choices are frozen first."""
import csv,gc,json,time,traceback
import numpy as np
from flint import fmpq
from sklearn.preprocessing import MinMaxScaler
from certified_order import auc_fraction,encode_order
from bandwidth_contract import fit_scale,frozen_bandwidth,UndefinedScale
from native import CertifiedEngine
from outer_cache import ReadOnlyNative
from common import OUT,SOURCE_A,GiB,sha,array_sha,save,write_csv,load_input,peak_rss

def aq(row):return fmpq(int(row['AUC_numerator']),int(row['AUC_denominator']))

def execute(dataset,seed,registry):
    folder=OUT/'tasks'/f'{dataset}__{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():
        done=json.loads((folder/'complete.json').read_text())
        if done['registry_fingerprint']!=registry['fingerprint']:raise ValueError('incompatible completion')
        for r in done['artifact_hashes']:
            if sha(folder/r['file'])!=r['sha256']:raise ValueError('changed completed artifact')
        return done
    if (folder/'configuration.json').exists():raise FileExistsError('partial task retained; explicit new attempt required')
    start=time.perf_counter();p=json.loads((OUT/'protocol.json').read_text());d,inp=load_input(dataset,seed)
    cache=ReadOnlyNative(dataset,seed,inp,registry['fingerprint']);scaler=MinMaxScaler().fit(d['train_x']);train=scaler.transform(d['train_x'])
    save(folder/'configuration.json',dict(dataset=dataset,seed=seed,registry_fingerprint=registry['fingerprint'],input_sha256=inp,formal_outer_evaluation=True,independent_confirmation=False,
        order='native',extra_groups=1,L=8,k=8,other_methods_run=0))
    save(folder/'scaling.json',dict(kind='MinMaxScaler',data_min=scaler.data_min_,data_max=scaler.data_max_,scale=scaler.scale_,min=scaler.min_,clip=False,train_indices=d['train_indices'],test_indices=d['test_indices']))
    geom,old,source=cache.native(train,'fit');save(folder/'source_native_fit.json',source)
    scale=None;reason=None
    try:scale=fit_scale(geom['distance'])
    except UndefinedScale as error:reason=f'{type(error).__name__}: {error}'
    save(folder/'training_scale.json',dict(s_train_q=None if scale is None else str(scale),s_train_float_preview=None if scale is None else float(scale),source_batch='outer_training_only',
        frozen_for_test=True,geometry_sha256=source['geometry']['sha256'],status='success' if scale is not None else 'undefined',reason=reason))
    local=cache.local(train,geom,d['train_indices'],'fit');grid=[];keyrows=[];keyarrays=[];best=None;bestkeys=None;supp=None;failures=[];kernel_costs=[]
    for beta in p['bandwidth_grid']:
        engine=None
        try:
            eff=frozen_bandwidth('scaled',beta,None if scale is None else str(scale));tick=time.perf_counter();engine=CertifiedEngine(geom['distance'],eff,len(train),32*GiB,largest_group=local['largest_reference']);engine._ensure()
            kernel_costs.append(dict(phase='training_search',beta=beta,seconds=time.perf_counter()-tick,n_balls=len(geom['distance']),bits=engine.bits))
            for alpha in p['alpha_grid']:
                tick=time.perf_counter()
                try:
                    pred=engine.rank(geom['membership'],local['local'],alpha);keys=pred['rank_keys'];value=auc_fraction(d['train_y'],keys)
                    row=dict(dataset=dataset,seed=seed,method='D',candidate=beta,beta=beta,alpha=alpha,status='success',AUC=float(value),AUC_numerator=int(value.p),AUC_denominator=int(value.q),
                        rank_sha256=array_sha(keys),bits=pred['bits_used'],rank_seconds=time.perf_counter()-tick,s_train_q=str(scale),effective_bandwidth_q=str(eff))
                    keyrows.append(len(grid));keyarrays.append(keys.copy());grid.append(row)
                    if best is None or value>aq(best):best=row.copy();bestkeys=keys.copy()
                    if beta==.4 and (supp is None or value>aq(supp)):supp=row.copy()
                except Exception as error:
                    grid.append(dict(dataset=dataset,seed=seed,method='D',candidate=beta,beta=beta,alpha=alpha,status='failed',reason=f'{type(error).__name__}: {error}'));failures.append(dict(phase='training_rank',beta=beta,alpha=alpha,reason=str(error)))
        except Exception as error:
            for alpha in p['alpha_grid']:grid.append(dict(dataset=dataset,seed=seed,method='D',candidate=beta,beta=beta,alpha=alpha,status='failed',reason=f'{type(error).__name__}: {error}'))
            failures.append(dict(phase='training_kernel',beta=beta,reason=f'{type(error).__name__}: {error}',traceback=traceback.format_exc()))
        finally:
            del engine;gc.collect()
    assert len(grid)==180
    write_csv(folder/'training_candidates.csv',grid);write_csv(folder/'kernel_timings.csv',kernel_costs)
    if keyarrays:np.savez_compressed(folder/'all_training_candidate_rank_keys.npz',candidate_row=np.asarray(keyrows,dtype=np.int64),rank_keys=np.vstack(keyarrays))
    del keyarrays
    if any(r['status']!='success' for r in grid):best=None;bestkeys=None
    if any(r['status']!='success' for r in grid if r['beta']==.4):supp=None
    def params(row):
        return dict(row,L=8,k=8,local_normalization='A',extra_groups=1,order='native',selection='first strict exact outer-training AUC maximum; all required candidates succeeded',
            test_used_for_selection=False,s_train_frozen=True,beta_frozen=True,registry_fingerprint=registry['fingerprint'])
    if best is not None:save(folder/'D/selected_parameters.json',params(best))
    if supp is not None:save(folder/'D/component_train_alpha_parameters.json',params(supp))
    save(folder/'selection_freeze.json',dict(main=None if best is None else params(best),supplementary=None if supp is None else params(supp),all_choices_frozen=True,test_AUC_used=False,timestamp_unix=time.time()))
    del train,geom,old,local;gc.collect()
    results=[];score_records=[];ordinal=0;regressions=[];local_costs=[]
    variants=[('main','full_GBFES'),('module','full_GBFES'),('module','without_reference'),('module','without_MGB'),('module','without_Gaussian'),
        ('component','GRFE'),('component','GBLOF'),('component','fusion_fixed'),('component','fusion_train_alpha'),
        ('common_component','global_only_at_D_parameters'),('common_component','local_only_at_D_parameters')]
    for phase in ['fit','test']:
      features=scaler.transform(d['train_x' if phase=='fit' else 'test_x']);labels=d['train_y' if phase=='fit' else 'test_y'];indices=d['train_indices' if phase=='fit' else 'test_indices']
      try:
        geom,old,source=cache.native(features,phase);save(folder/f'source_native_{phase}.json',source)
        merged=cache.local(features,geom,indices,phase,'merged');unmerged=cache.local(features,geom,indices,phase,'unmerged')
        locals={'merged_extended':merged['local'],'unmerged_extended':unmerged['local'],'merged_original':old['merged']}
        largest=max(merged['largest_reference'],unmerged['largest_reference'])
        for mode,loc in [('merged',merged),('unmerged',unmerged)]:local_costs.append(dict(phase=phase,mode=mode,seconds=loc['seconds'],largest_reference=loc['largest_reference']))
        specs=[]
        for section,variant in variants:
            item=dict(dataset=dataset,seed=seed,method='D',phase=phase,section=section,variant=variant,L=8,k=8,local_normalization='A',order='native',
                s_train_q=None if scale is None else str(scale),scale_reestimated_on_test=False,local_mode='merged_original' if variant=='without_reference' else 'unmerged_extended' if variant=='without_MGB' else 'merged_extended')
            try:
                if section in ['main','module','common_component']:
                    if best is None:raise ValueError('complete main training grid missing; no inherited module retuning')
                    beta=best['beta'];alpha=1 if variant=='global_only_at_D_parameters' else 0 if variant=='local_only_at_D_parameters' else best['alpha']
                elif variant=='fusion_train_alpha':
                    if supp is None:raise ValueError('complete fixed beta0.4 alpha grid unavailable')
                    beta=.4;alpha=supp['alpha']
                else:beta=.4;alpha=p['ablation']['component_alphas'][variant]
                eff=None if variant=='without_Gaussian' or alpha==0 else frozen_bandwidth('scaled',beta,None if scale is None else str(scale))
                item.update(beta=beta,candidate=beta,alpha=alpha,effective_bandwidth_q=None if eff is None else str(eff),global_inactive=alpha==0,linear_relation=variant=='without_Gaussian',status='pending');specs.append(item)
            except Exception as error:
                item.update(status='failed_dependency',reason=f'{type(error).__name__}: {error}');results.append(item);failures.append(item.copy())
        grouped={}
        for item in specs:grouped.setdefault('inactive' if item['global_inactive'] else item['effective_bandwidth_q'],[]).append(item)
        for kernel,items in grouped.items():
            engine=None;reference=None;predictions={}
            try:
                if kernel!='inactive':
                    tick=time.perf_counter();eff=None if kernel is None else fmpq(kernel);engine=CertifiedEngine(geom['distance'],eff,len(features),32*GiB,largest_group=largest);engine._ensure()
                    kernel_costs.append(dict(phase=phase,beta=items[0]['beta'],linear_relation=kernel is None,seconds=time.perf_counter()-tick,n_balls=len(geom['distance']),bits=engine.bits))
                    if len(geom['distance'])<=256:reference=CertifiedEngine(geom['distance'],eff,len(features),32*GiB,mode='reference',largest_group=largest)
                for item in items:
                    identity=item['alpha'],item['local_mode'];tick=time.perf_counter()
                    try:
                        if identity not in predictions:
                            loc=locals[item['local_mode']];alpha=item['alpha']
                            if kernel=='inactive':pred=dict(rank_keys=encode_order(loc),bits_used=0,precision_history=[],formula_value_intervals=[str(v) for v in loc])
                            else:pred=engine.rank(geom['membership'],loc,alpha,True)
                            keys=pred['rank_keys'];value=auc_fraction(labels,keys)
                            if reference is not None:
                                other=reference.rank(geom['membership'],loc,alpha)
                                if not np.array_equal(keys,other['rank_keys']) or auc_fraction(labels,other['rank_keys'])!=value:raise AssertionError('literal reference order/ties/AUC mismatch')
                            ordinal+=1;stem=f'{phase}__score{ordinal:03d}';path=folder/'scores'/(stem+'.npz');path.parent.mkdir(exist_ok=True)
                            np.savez_compressed(path,scores=keys,rank_keys=keys,labels=labels,original_indices=indices,certified_order=True,true_ties_preserved=True)
                            formula=path.with_suffix('.json');save(formula,dict(values=pred['formula_value_intervals'],alpha=alpha,beta=item['beta'],effective_bandwidth_q=item['effective_bandwidth_q'],s_train_q=None if scale is None else str(scale),
                                local_mode=item['local_mode'],linear_relation=item['linear_relation'],scale_reestimated_on_test=False,precision_history=pred['precision_history']))
                            shared=dict(AUC=float(value),AUC_numerator=int(value.p),AUC_denominator=int(value.q),bits=pred['bits_used'],rank_sha256=array_sha(keys),true_rank_classes=len(np.unique(keys)),
                                score_file=str(path.relative_to(folder)),score_sha256=sha(path),formula_file=str(formula.relative_to(folder)),formula_sha256=sha(formula),unique_score_seconds=time.perf_counter()-tick,
                                reference_checked=kernel=='inactive' or reference is not None)
                            predictions[identity]=shared;score_records.append(dict(phase=phase,**shared))
                        shared=predictions[identity]
                        if phase=='fit' and item['section']=='main' and shared['rank_sha256']!=array_sha(bestkeys):raise AssertionError('selected fit scoring differs from candidate')
                        if phase=='fit' and item['variant']=='without_reference':
                            oldrows=list(csv.DictReader((SOURCE_A/'tasks'/f'{dataset}__{seed}'/'training_candidates.csv').open()))
                            arow=next(r for r in oldrows if r['method']=='GBFES_scale_adapted' and float(r['candidate'])==item['beta'] and float(r['alpha'])==item['alpha'])
                            if shared['rank_sha256']!=arow['rank_sha256'] or aq(shared)!=aq(arow):raise AssertionError('A-compatible common-parameter train scorer mismatch')
                            regressions.append(dict(phase=phase,condition='A_at_D_selected_parameters',full_order_ties_AUC_match=True,source=str(SOURCE_A/'tasks'/f'{dataset}__{seed}'/'training_candidates.csv')))
                        item.update(shared,status='success',n_samples=len(features),n_balls=len(geom['distance']));results.append(item)
                    except Exception as error:
                        item.update(status='failed_scoring',reason=f'{type(error).__name__}: {error}');results.append(item);failures.append(dict(item,traceback=traceback.format_exc()))
            except Exception as error:
                for item in items:
                    item.update(status='failed_kernel',reason=f'{type(error).__name__}: {error}');results.append(item);failures.append(item.copy())
            finally:
                del engine,reference;gc.collect()
        del geom,old,merged,unmerged,locals,features;gc.collect()
      except Exception as error:
        failures.append(dict(phase=phase,reason=f'{type(error).__name__}: {error}',traceback=traceback.format_exc()))
        for section,variant in variants:results.append(dict(dataset=dataset,seed=seed,method='D',phase=phase,section=section,variant=variant,status='failed_geometry_or_local',reason=f'{type(error).__name__}: {error}'))
    write_csv(folder/'results.csv',results);save(folder/'failures.json',failures);save(folder/'A_common_parameter_regression.json',regressions);save(folder/'unique_score_sources.json',score_records)
    write_csv(folder/'local_costs.csv',local_costs);write_csv(folder/'kernel_timings.csv',kernel_costs)
    done=dict(dataset=dataset,seed=seed,registry_fingerprint=registry['fingerprint'],smoke=False,independent_confirmation=False,other_methods_run=0,
        main_complete=all(sum(r['section']=='main' and r['phase']==ph and r['status']=='success' for r in results)==1 for ph in ['fit','test']),
        candidate_rows=len(grid),candidate_successes=sum(r['status']=='success' for r in grid),expected_test_conditions=11,successful_test_conditions=sum(r['phase']=='test' and r['status']=='success' for r in results),failure_events=len(failures),
        runtime_seconds=time.perf_counter()-start,peak_rss_bytes=peak_rss(),s_train_q=None if scale is None else str(scale))
    done['artifact_hashes']=[dict(file=str(v.relative_to(folder)),sha256=sha(v)) for v in sorted(folder.rglob('*')) if v.is_file() and v.name!='complete.json']
    save(folder/'D/complete.json',dict(main_complete=done['main_complete'],selected_parameters_file='selected_parameters.json',registry_fingerprint=registry['fingerprint'],test_conditions=done['successful_test_conditions']))
    done['artifact_hashes'].append(dict(file='D/complete.json',sha256=sha(folder/'D/complete.json')))
    save(folder/'complete.json',done);return done
