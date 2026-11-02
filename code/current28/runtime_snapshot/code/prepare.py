"""Audit sources and freeze the plan before any formal measurement."""
import importlib.metadata
import os
import platform
import shutil
import sys
import time
from runtime_common import *


def main():
    assert not (OUT / 'code_versions.json').exists(), 'do not replace a frozen measurement plan'
    for p in ('inputs', 'tasks', 'checks', 'logs'): (OUT / p).mkdir(exist_ok=True)
    old_list = read_csv(S63 / '最终28数据集清单.csv')
    datasets = [r['dataset'] for r in old_list]
    assert datasets == sorted(datasets) and len(datasets) == len(set(datasets)) == 28
    assert {'satimage2', 'iris_Irisvirginica_11_variant1'} <= set(datasets)
    assert not {'annthyroid', 'audiology_variant1'} & set(datasets)
    shutil.copy2(S63 / '最终28数据集清单.csv', OUT / '最终28数据集清单.csv')
    copied = []
    for root, dest, paths in (
        (SOURCE / 'runtime/gbfes', OUT / 'frozen/gbfes', (SOURCE / 'runtime/gbfes').rglob('*.py')),
        (SOURCE / 'code', OUT / 'frozen/batch', [SOURCE / 'code' / f for f in ('gbfes_batch.py', 'preprocessing.py')])):
        for p in paths:
            if '__pycache__' in p.parts: continue
            q = dest / p.relative_to(root); q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q); assert sha(p) == sha(q)
            copied.append(dict(source=str(p), copy=str(q.relative_to(OUT)), sha256=sha(p)))
    write_csv(OUT / 'checks/frozen_source_identity.csv', copied)
    n = numerics(); original_version = n['source_common'].verify()['fingerprint']
    assert original_version == '6acb398ca1223092425aba2f26e4261b586456d7e602aeada41cf90cde69f7a0'
    inventory = {r['file']: r['sha256'] for r in read_csv(SOURCE / 'delivery_inventory.csv')}
    hashes = {}; audit = []; failures = []; plan = []
    def source(p, expected=None):
        p = Path(p); digest = sha(p)
        check = expected if expected is not None else inventory.get(str(p.relative_to(SOURCE)))
        if check is not None: assert digest == check, f'changed source {p}'
        hashes[str(p)] = digest
        return p
    data_registry = load(source(SOURCE / 'data_registry.json'))
    split_registry = load(source(SOURCE / 'split_registry.json'))
    for row in old_list:
      dataset = row['dataset']
      for seed in (42, 43, 44):
        key = f'{dataset}__{seed}'; folder = OUT / 'inputs' / key; folder.mkdir(exist_ok=True)
        try:
            dr = data_registry[dataset]; sr = split_registry[key]
            data_path = source(SOURCE / dr['file'], dr['sha256'])
            split_path = source(SOURCE / sr['file'], sr['sha256'])
            data = arrays(data_path); split = arrays(split_path)
            ids = split['test_indices']; train_ids = split['train_indices']; y = data['y']; raw = data['X'][ids]
            assert not np.intersect1d(ids, train_ids).size
            assert np.array_equal(np.sort(np.r_[ids, train_ids]), np.arange(len(y)))
            assert (y[train_ids] == 0).all() and len(train_ids) == int((y == 0).sum()) // 2
            assert (y[ids] == 1).sum() == (y == 1).sum()
            metadata = {}; method_sources = {}
            for method in ('GBFES', 'LOF'):
                f = SOURCE / 'jobs' / method / key
                complete = load(source(f / 'complete.json'))
                selected = load(source(f / 'selected_parameters.json'))
                scaling = load(source(f / 'scaling.json', complete['scaling_sha256']))
                scores = arrays(source(SOURCE / complete['scores_file'], complete['scores_sha256']))
                assert complete['status'] == 'success' and complete['version'] == original_version
                assert complete['data_sha256'] == dr['sha256'] and complete['split_sha256'] == sr['sha256']
                assert selected['parameters'] == complete['selected_parameters']
                assert selected['all_candidates_successful'] and complete['successful_candidates'] == complete['expected_candidates']
                assert np.array_equal(scores['original_indices'], ids) and np.array_equal(scores['labels'], y[ids])
                assert array_sha(ids) == complete['test_indices_sha256'] == scaling['fit_indices_sha256']
                score = scores['rank_keys'] if method == 'GBFES' else scores['scores']
                assert independent_auc(y[ids], score) == Fraction(complete['AUC_numerator'], complete['AUC_denominator'])
                scaler, columns = restore_scaler(scaling, raw.shape[1])
                transformed = apply_transform(raw, scaler, columns)
                assert array_sha(transformed) == scaling['feature_sha256']
                metadata[method] = scaling
                method_sources[method] = dict(complete=str(f / 'complete.json'), selected=str(f / 'selected_parameters.json'),
                    scores=str(SOURCE / complete['scores_file']), scaling=str(f / 'scaling.json'),
                    parameters=selected['parameters'], AUC_numerator=complete['AUC_numerator'], AUC_denominator=complete['AUC_denominator'])
                for filename in ('complete.json', 'selected_parameters.json', 'scaling.json'):
                    shutil.copy2(f / filename, folder / f'{method}_{filename}')
                shutil.copy2(SOURCE / complete['scores_file'], folder / f'{method}_reference_scores.npz')
            assert metadata['GBFES'] == metadata['LOF'], 'method preprocessing differs'
            selected = method_sources['GBFES']['parameters']
            assert selected['L'] == selected['k'] == 8 and selected['scale_source'] == 'complete_test_batch'
            pm_path = source(SOURCE / 'preflight/partitions' / f'{key}.json'); pm = load(pm_path)
            pp_path = source(pm_path.with_suffix('.npz'), pm['partition_sha256'])
            assert pm['feature_sha256'] == array_sha(transformed) and pm['indices_sha256'] == array_sha(ids)
            assert pm['phase_seed'] == seed + 20000 and pm['L'] == 8
            assert n['fmpq'](selected['effective_sigma_q']) == n['certified'].exact(selected['beta']) * n['fmpq'](selected['test_batch_distance_scale_q'])
            reference_files = []
            for p in (pp_path, SOURCE / 'jobs/GBFES' / key / 'local_components.npz',
                      SOURCE / 'jobs/GBFES' / key / 'test_batch_distance_scale.json',
                      SOURCE / 'jobs/GBFES' / key / 'neighborhood.json'):
                source(p); dest = folder / p.name; shutil.copy2(p, dest); reference_files.append(dest)
            (folder / f'{key}.npz').rename(folder / 'reference_partition.npz')
            save_npz(folder / 'raw_test.npz', raw_features=raw, labels=y[ids], original_indices=ids)
            save_npz(folder / 'split.npz', **split)
            info = dict(dataset=dataset, display_name=row['display_name'], table_order=int(row['table_order']), seed=seed,
                n_test=len(ids), n_features=raw.shape[1], normal=int((y[ids] == 0).sum()), anomaly=int((y[ids] == 1).sum()),
                n_balls=pm['n_balls'], raw_feature_sha256=array_sha(raw), feature_sha256=array_sha(transformed),
                test_indices_sha256=array_sha(ids), source_version=original_version, sources=method_sources,
                raw_data_source=str(data_path), split_source=str(split_path), source_files={p: h for p, h in hashes.items() if key in p or p == str(data_path)},
                input_files={p.name: sha(p) for p in folder.iterdir() if p.is_file() and p.name != 'manifest.json'},
                status='ready', source_timing_reused=False)
            save(folder / 'manifest.json', info)
            audit.append(dict(dataset=dataset, seed=seed, status='ready', n_test=len(ids), n_balls=pm['n_balls'],
                LOF_k=method_sources['LOF']['parameters']['k'], alpha=selected['alpha'], beta=selected['beta'],
                actual_sigma_q=selected['effective_sigma_q'], input_order_verified=True, scaler_restored_exactly=True))
        except Exception as error:
            info = dict(dataset=dataset, seed=seed, status='missing_or_invalid_input', reason=f'{type(error).__name__}: {error}')
            save(folder / 'manifest.json', info); audit.append(info); failures.append(info)
        for method in (('GBFES', 'LOF') if seed == 43 else ('LOF', 'GBFES')):
            plan.append(dict(sequence_id=len(plan) + 1, table_order=int(row['table_order']), dataset=dataset,
                display_name=row['display_name'], seed=seed, method=method, input_status=info['status'],
                timeout_seconds=3600, reused=False))
    write_csv(OUT / 'checks/input_parameter_audit.csv', audit)
    save(OUT / 'checks/input_failures.json', failures)
    write_csv(OUT / 'task_plan.csv', plan)
    save(OUT / 'source_asset_hashes.json', hashes)
    save(OUT / 'checks/reuse_inventory.json', dict(reused_measurements=0, fresh_measurements=len(plan),
        examined=[dict(source=str(BASE / 'GBFES_paper_supplement24_20261029/timing'), reusable=False,
            reason='older training-split protocol, training-fitted scaling and bandwidth, different inputs and selected parameters'),
            dict(source=str(SOURCE / 'jobs'), reusable=False, reason='runtime includes parameter search, I/O and validation'),
            dict(source=str(S63), reusable=False, reason='cached GB structures and different boundary; not fresh scoring timing')]))
    import scipy, sklearn, flint, pyod
    assert pyod.__version__ == '2.0.6'
    from threadpoolctl import threadpool_limits, threadpool_info
    limiter = threadpool_limits(limits=1)
    affinity = sorted(os.sched_getaffinity(0)); cpu = affinity[0]
    packages = {name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'scikit-learn', 'pyod',
        'python-flint', 'numba', 'llvmlite', 'threadpoolctl', 'joblib')}
    env = dict(python=sys.version, executable=sys.executable, CPU=next(l.split(':', 1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),
        OS=platform.platform(), os_release=Path('/etc/os-release').read_text(), dependencies=packages,
        available_affinity=affinity, scoring_cpu_affinity=[cpu], threads=1, thread_env={k: os.environ[k] for k in THREAD_VARIABLES},
        threadpools=threadpool_info(), flint_threads=getattr(n['ctx'], 'threads', 'not_exposed'),
        cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip(), memory_limit_bytes=int(Path('/sys/fs/cgroup/memory.max').read_text()),
        clock=time.get_clock_info('perf_counter').__dict__, timezone='Asia/Shanghai', created_unix=time.time())
    save(OUT / 'environment.json', env)
    protocol = dict(scope='section6.5 fixed-parameter complete-test scoring runtime only', datasets=datasets, seeds=[42, 43, 44],
        expected_measurements=168, methods=['LOF', 'GBFES'], source_version=original_version, pyod='2.0.6',
        data_and_parameters='November1 archived actual indices/order, full-test-label-selected alpha/beta/actual sigma or LOF k; no parameter search',
        preprocessing='Restore complete-test fitted MinMax statistics before timer. Time raw.copy and frozen boolean-column transform/scatter. No statistic fitting.',
        GBFES_includes=['archived preprocessing transform', 'fresh original GB partition with seed+20000 and L8',
            'original distance geometry and MGB merge', 'nearest1 other MGB reference extension', 'local LOF kcap8 and localA normalization',
            'Gaussian global relation/GRFE at archived exact actual sigma', 'fusion at archived alpha and mandatory certified ranking'],
        LOF_includes=['same archived preprocessing transform', 'construct PyOD2.0.6 LOF with archived fixed k (effective min(k,n-1)), n_jobs1,noveltyFalse',
            'fit complete test batch and produce decision_scores_ in original batch order'],
        excludes=['imports', 'input/parameter/statistic loading', 'preprocessing statistic fitting', 'bandwidth scale fitting',
            'search', 'synthetic warmup', 'file I/O', 'AUC', 'independent checks', 'score export'],
        warmup=dict(seed=70923, shape=[64, 4], distribution='numpy default_rng normal', methods=['LOF', 'GBFES'],
            performed='both methods before every formal measurement in a fresh worker; no real task data', L=8, k=8, alpha=.5, actual_sigma=.4),
        timer='time.perf_counter_ns; exactly one scoring function call, nanoseconds retained', threads=1,
        serial=True, worker_cpu_affinity=[cpu], order='datasets alphabetically; seeds42/43/44;42,44 LOF then GBFES;43 GBFES then LOF',
        no_score_structure_cache=True, no_warmup_structure_reuse=True, no_labels_passed_to_scoring=True,
        source_original_geometry_and_numerics_unchanged=True, kernel_budget_bytes=52*GiB,
        score_direction='native high=anomaly; never select or flip sign using AUC', timeout_seconds=3600,
        memory='Linux VmHWM/ru_maxrss reset using /proc/self/clear_refs=5 immediately before formal scoring; read peak immediately after timer and before independent checks; resident peak includes loaded dependencies/raw inputs baseline',
        aggregation='only successful source-identical measurements; dataset mean/sample SD ddof1 over 3 seeds; equal dataset weights28; ratio=meanGBFES/meanLOF',
        posthoc_exploratory_datasets=True, full_test_labels_used_for_original_parameter_selection=True,
        other_experiments_not_run=True, original_paper_not_modified=True)
    save(OUT / 'protocol.json', protocol)
    save(OUT / 'code_versions.json', registry())
    save(OUT / 'checks/preparation.json', dict(passed=not failures, ready_batches=len(audit)-len(failures),
        expected_batches=84, planned_measurements=len(plan), missing=len(failures), source_version=original_version,
        scientific_fingerprint=verify_frozen()))
    print(load(OUT / 'checks/preparation.json'), flush=True)


if __name__ == '__main__': main()
