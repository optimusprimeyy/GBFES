"""Sequential single-thread, uncached, selected-parameter TEST scoring only."""
import csv,gc,json,os,platform,resource,time
from pathlib import Path
import numpy as np
from pyod.models.lof import LOF
from sklearn.preprocessing import MinMaxScaler
from threadpoolctl import threadpool_limits,threadpool_info
from common import OUT,GiB,save,write_csv,sha,load_input,array_sha
from certified_order import auc_fraction
from bandwidth_contract import frozen_bandwidth,fit_scale
from native import CertifiedEngine
from supplement_core import SOURCE_D,geometry_fresh,extended_local,source_parameters,selected_source_score,validate_scaler

def D_score(raw_test,scaler,seed,bandwidth,alpha):
    # No file/cache access and no labels: the timer encompasses every operation here.
    features=scaler.transform(raw_test)
    geometry=geometry_fresh(features,seed+20000,8)
    # Original indices enter only deterministic dedup identities. Use caller's actual IDs.
    return features,geometry

def main(registry):
    started=time.perf_counter();p=json.loads((OUT/'protocol.json').read_text());receipts=[];failures=[]
    sources=list(csv.DictReader((SOURCE_D/'baseline_reuse_sources.csv').open()))
    source_rows={(r['dataset'],int(r['seed'])):r for r in sources if r['method']=='LOF'}
    # Symmetric method warmup: same deterministic synthetic64x4; no measured inputs.
    rng=np.random.default_rng(70923);warm=rng.normal(size=(64,4));warm_scaler=MinMaxScaler().fit(warm)
    tick=time.perf_counter();wx=warm_scaler.transform(warm);LOF(n_neighbors=8,n_jobs=1,novelty=False).fit(wx).decision_scores_
    lofwarm=time.perf_counter()-tick
    tick=time.perf_counter();wx=warm_scaler.transform(warm);wg=geometry_fresh(wx,20042,8);wl=extended_local(wx,wg,np.arange(64),8);ws=fit_scale(wg['distance'])
    we=CertifiedEngine(wg['distance'],frozen_bandwidth('scaled',.4,str(ws)),len(wx),32*GiB,largest_group=wl['largest_reference']);we.rank(wg['membership'],wl['local'],.5)
    dwarm=time.perf_counter()-tick;del wx,wg,wl,we;gc.collect()
    cpu=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),'unknown')
    save(OUT/'timing/environment.json',dict(registry=registry,CPU=cpu,OS=platform.platform(),memory_limit_bytes=int(Path('/sys/fs/cgroup/memory.max').read_text()),cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
        threads=1,threadpools=threadpool_info(),warmup_rule=p['timing']['warmup'],warmup_LOF_seconds=lofwarm,warmup_D_seconds=dwarm,
        includes=p['timing']['includes'],excludes=p['timing']['excludes'],preprocessing='reconstruct train-fitted MinMaxScaler, verify frozen statistics; ONLY transform timed',
        order_rule='seed42/44: LOF then D; seed43: D then LOF; fixed before measurement',cache_read_inside_timer=False,precision_lowered=False))
    for dataset in p['datasets']:
      for seed in p['seeds']:
        key=f'{dataset}__{seed}';d,input_sha=load_input(dataset,seed);scaler=MinMaxScaler().fit(d['train_x']);validate_scaler(scaler,dataset,seed)
        src=source_rows[(dataset,seed)];cp=Path(src['source_complete']);assert sha(cp)==src['source_complete_sha256'];cfg=json.loads(cp.read_text());k=cfg['parameters']['k']
        with np.load(src['source_scores']) as z:oldLOF=z['scores'].copy();assert np.array_equal(z['original_indices'],d['test_indices'])
        saved_scaling=json.loads(Path(src['source_scaling']).read_text())
        assert saved_scaling['kind']=='minmax' and not saved_scaling['clip']
        assert np.array_equal(saved_scaling['fit_min'],scaler.data_min_) and np.array_equal(saved_scaling['fit_max'],scaler.data_max_)
        par=source_parameters(dataset,seed);bandwidth=frozen_bandwidth('scaled',par['beta'],par['s_train_q']);alpha=par['alpha']
        oldDrow,oldD=selected_source_score(dataset,seed,'test','main','full_GBFES')
        for method in (['D','LOF'] if seed==43 else ['LOF','D']):
          gc.collect();cpu0=time.process_time();rss0=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
          try:
            if method=='LOF':
                t0=time.perf_counter()
                transformed=scaler.transform(d['test_x']);detector=LOF(n_neighbors=min(k,len(transformed)-1),n_jobs=1,novelty=False).fit(transformed);keys=detector.decision_scores_
                seconds=time.perf_counter()-t0
                raw_identical=bool(np.array_equal(keys,oldLOF));reference=oldLOF;value=auc_fraction(d['test_y'],keys)
                assert value==auc_fraction(d['test_y'],oldLOF)
                if not raw_identical:raise AssertionError('LOF uncached score values differ from official source')
                del detector,transformed
            else:
                t0=time.perf_counter()
                transformed=scaler.transform(d['test_x']);geometry=geometry_fresh(transformed,seed+20000,8)
                local=extended_local(transformed,geometry,d['test_indices'],8)
                engine=CertifiedEngine(geometry['distance'],bandwidth,len(transformed),32*GiB,largest_group=local['largest_reference'])
                pred=engine.rank(geometry['membership'],local['local'],alpha);keys=pred['rank_keys']
                seconds=time.perf_counter()-t0
                raw_identical=bool(np.array_equal(keys,oldD));reference=oldD;value=auc_fraction(d['test_y'],keys)
                if not raw_identical or value!=auc_fraction(d['test_y'],oldD):raise AssertionError('D uncached order/true ties/AUC differs from official source')
                del geometry,local,engine,pred,transformed
            row=dict(dataset=dataset,seed=seed,method=method,status='success',seconds=seconds,CPU_seconds_including_post_timer_AUC_check=time.process_time()-cpu0,
                AUC=float(value),AUC_numerator=int(value.p),AUC_denominator=int(value.q),official_AUC_identical=True,full_scores_or_certified_ranks_identical=raw_identical,
                selected_k=k if method=='LOF' else 8,beta=par['beta'] if method=='D' else '',alpha=alpha if method=='D' else '',s_train_q=par['s_train_q'] if method=='D' else '',
                source_selected_parameters=str(cp) if method=='LOF' else str(SOURCE_D/'tasks'/key/'D/selected_parameters.json'),rank_or_score_sha256=array_sha(keys),
                process_cumulative_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,process_peak_before_bytes=rss0,cached_test_components_used=False,threads=1)
            receipts.append(row)
          except Exception as error:
            row=dict(dataset=dataset,seed=seed,method=method,status='failed',reason=f'{type(error).__name__}: {error}');receipts.append(row);failures.append(row)
          save(OUT/'timing/progress.json',dict(completed=len(receipts),expected=144,failures=len(failures),latest_dataset=dataset,latest_seed=seed))
          write_csv(OUT/'timing/details.csv',receipts);save(OUT/'timing/failures.json',failures)
        print(json.dumps(dict(timing_completed=len(receipts),dataset=dataset,seed=seed,failures=len(failures))),flush=True)
    result=dict(passed=len(receipts)==144 and not failures,measurements=len(receipts),expected=144,failures=failures,wall_seconds=time.perf_counter()-started,version=registry,sequential=True)
    save(OUT/'checks/timing_complete.json',result);return result
