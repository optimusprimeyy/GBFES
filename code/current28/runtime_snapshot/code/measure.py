"""One isolated, warmed, uncached formal scoring measurement."""
import gc
import resource
import signal
import sys
import time
import traceback
from runtime_common import *


def score_lof(raw, scaler, columns, k, n):
    features = apply_transform(raw, scaler, columns)
    detector = n['LOF'](n_neighbors=min(k, len(features)-1), n_jobs=1, novelty=False).fit(features)
    scores = detector.decision_scores_
    return dict(features=features, detector=detector, scores=scores)


def score_gbfes(raw, scaler, columns, seed, indices, sigma, alpha, n):
    features = apply_transform(raw, scaler, columns)
    part = n['partition'](features, seed+20000, 8)
    geometry = n['geometry'](features, part)
    local = n['local'](features, geometry, indices, 8)
    engine = n['engine'](geometry['distance'], sigma, len(features), 52*GiB,
                         largest_group=local['largest_reference'])
    prediction = engine.rank(geometry['membership'], local['local'], alpha)
    return dict(features=features, partition=part, geometry=geometry, local=local,
                engine=engine, prediction=prediction, scores=prediction['rank_keys'])


def warmup(n):
    raw = np.random.default_rng(70923).normal(size=(64, 4))
    columns = np.ones(4, dtype=bool)
    scaler = MinMaxScaler(clip=False).fit(raw[:, columns])
    started = time.perf_counter_ns()
    result = score_lof(raw, scaler, columns, 8, n)
    lof_ns = time.perf_counter_ns()-started
    assert np.isfinite(result['scores']).all()
    del result; gc.collect()
    started = time.perf_counter_ns()
    result = score_gbfes(raw, scaler, columns, 42, np.arange(64), n['certified'].exact(.4), .5, n)
    gbfes_ns = time.perf_counter_ns()-started
    assert len(result['scores']) == 64
    del result; gc.collect()
    return dict(LOF_seconds=lof_ns/1e9, GBFES_seconds=gbfes_ns/1e9, synthetic_seed=70923,
                n_samples=64, n_features=4, actual_task_structures_warmed=False)


def expired(signum, frame): raise TimeoutError('formal scoring exceeded3600seconds')


def main(dataset, seed, method):
    task_start = time.perf_counter_ns()
    directory = OUT / 'tasks' / f'{dataset}__{seed}' / method
    directory.mkdir(parents=True, exist_ok=True)
    assert not (directory / 'measurement.json').exists(), 'never overwrite a formal measurement'
    base = dict(dataset=dataset, seed=seed, method=method, status='starting', reused=False,
                cached_scoring_structures_used=False, source_version=load(OUT / 'protocol.json')['source_version'])
    t0 = None
    try:
        version = verify_frozen(); p = load(OUT / 'protocol.json')
        os.sched_setaffinity(0, set(p['worker_cpu_affinity']))
        from threadpoolctl import threadpool_limits, threadpool_info
        limiter = threadpool_limits(limits=1)
        n = numerics()
        warmed = warmup(n)
        source = OUT / 'inputs' / f'{dataset}__{seed}'
        manifest = load(source / 'manifest.json')
        assert manifest['status'] == 'ready'
        # Only raw features, sample identities, parameters and scaler statistics
        # enter the worker before the clock. No archived scoring structure loads.
        for filename in ('raw_test.npz', f'{method}_scaling.json', f'{method}_selected_parameters.json'):
            assert sha(source / filename) == manifest['input_files'][filename]
        batch = arrays(source / 'raw_test.npz')
        raw = batch['raw_features']; labels = batch['labels']; indices = batch['original_indices']
        assert array_sha(raw) == manifest['raw_feature_sha256']
        assert array_sha(indices) == manifest['test_indices_sha256']
        scaling = load(source / f'{method}_scaling.json')
        scaler, columns = restore_scaler(scaling, raw.shape[1])
        parameters = load(source / f'{method}_selected_parameters.json')['parameters']
        sigma = n['fmpq'](parameters['effective_sigma_q']) if method == 'GBFES' else None
        alpha = parameters['alpha'] if method == 'GBFES' else None
        k = int(parameters['k'])
        signal.signal(signal.SIGALRM, expired)
        start_unix = time.time()
        cpu0 = time.process_time_ns()
        gc.collect()
        # Linux accepts5 to reset the resident high-water mark to current RSS.
        # Reset and baseline read occur outside perf_counter's measurement.
        Path('/proc/self/clear_refs').write_text('5\n')
        baseline_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        signal.setitimer(signal.ITIMER_REAL, 3600)
        t0 = time.perf_counter_ns()
        if method == 'LOF':
            result = score_lof(raw, scaler, columns, k, n)
        else:
            result = score_gbfes(raw, scaler, columns, seed, indices, sigma, alpha, n)
        t1 = time.perf_counter_ns()
        signal.setitimer(signal.ITIMER_REAL, 0)
        usage = resource.getrusage(resource.RUSAGE_SELF)
        peak_rss = usage.ru_maxrss*1024
        cpu_ns = time.process_time_ns()-cpu0
        finish_unix = time.time()
        # All assertions, hashes, reference reads, AUC and exports are AFTER t1.
        seconds_ns = t1-t0
        base.update(status='measured_not_validated', seconds=seconds_ns/1e9, elapsed_ns=seconds_ns,
            start_perf_counter_ns=t0, end_perf_counter_ns=t1, start_unix=start_unix, finish_unix=finish_unix,
            CPU_seconds_with_timer_setup_and_teardown=cpu_ns/1e9, peak_RSS_bytes=peak_rss,
            baseline_RSS_bytes=baseline_rss, peak_RSS_increase_bytes=max(0, peak_rss-baseline_rss),
            memory_high_water_reset=True, warmup=warmed, parameters=parameters, alpha=alpha if alpha is not None else '',
            beta=parameters.get('beta', ''), actual_sigma_q=parameters.get('effective_sigma_q', ''),
            actual_sigma=float(sigma) if sigma is not None else '', selected_k=k,
            effective_k=min(k, len(raw)-1) if method == 'LOF' else 'per_reference_min(8,n_reference-1)',
            L=8 if method == 'GBFES' else '', n_test=len(raw), n_features=raw.shape[1],
            version=version, threads=1, CPU_affinity=sorted(os.sched_getaffinity(0)),
            threadpools=threadpool_info(), score_direction='native high=anomaly; no flip',
            source_selected_parameters=manifest['sources'][method]['selected'],
            feature_sha256=array_sha(result['features']), input_raw_sha256=manifest['raw_feature_sha256'],
            test_indices_sha256=array_sha(indices))
        save(directory / 'timing_before_validation.json', base)
        assert base['feature_sha256'] == manifest['feature_sha256'], 'transformed features changed'
        assert np.isfinite(result['scores']).all() and len(result['scores']) == len(indices)
        reference_file = source / f'{method}_reference_scores.npz'
        assert sha(reference_file) == manifest['input_files'][reference_file.name]
        reference = arrays(reference_file)
        assert np.array_equal(reference['labels'], labels) and np.array_equal(reference['original_indices'], indices)
        expected_scores = reference['rank_keys'] if method == 'GBFES' else reference['scores']
        identical = bool(np.array_equal(result['scores'], expected_scores))
        actual_auc = independent_auc(labels, result['scores'])
        archived_auc = Fraction(manifest['sources'][method]['AUC_numerator'], manifest['sources'][method]['AUC_denominator'])
        native_auc = n['certified'].auc_fraction(labels, result['scores'])
        assert actual_auc == Fraction(int(native_auc.p), int(native_auc.q)), 'independent AUC calculation mismatch'
        validation = dict(exact_scores_or_ranks_identical=identical, AUC_identical=actual_auc == archived_auc,
            actual_AUC=str(actual_auc), archived_AUC=str(archived_auc), input_order_identical=True,
            feature_values_identical=True, independent_rank_sum_AUC_checked=True,
            score_direction_fixed_by_implementation=True, reference_checks_inside_timer=False)
        if method == 'GBFES':
            for filename in ('reference_partition.npz', 'local_components.npz', 'test_batch_distance_scale.json', 'neighborhood.json'):
                assert sha(source / filename) == manifest['input_files'][filename]
            part = arrays(source / 'reference_partition.npz')
            validation['fresh_partition_identical'] = set(part) == set(result['partition']) and all(
                np.array_equal(part[name], result['partition'][name]) for name in part)
            original_local = arrays(source / 'local_components.npz')
            local = result['local']; geometry = result['geometry']
            scale = load(source / 'test_batch_distance_scale.json')
            validation['geometry_distance_identical'] = array_sha(geometry['distance']) == scale['geometry_distance_sha256']
            validation['raw_local_LOF_identical'] = bool(np.array_equal(original_local['raw_LOF'], local['raw']))
            validation['exact_local_normalization_identical'] = original_local['local_q'].tolist() == [str(v) for v in local['local']]
            neighborhood = load(source / 'neighborhood.json')
            validation['reference_plan_identical'] = neighborhood['groups'] == local['groups']
            validation['actual_sigma_restored_without_scale_refit'] = str(sigma) == parameters['effective_sigma_q']
            assert all(validation[name] for name in ('fresh_partition_identical', 'geometry_distance_identical',
                'raw_local_LOF_identical', 'exact_local_normalization_identical', 'reference_plan_identical',
                'actual_sigma_restored_without_scale_refit')), f'GBFES structure mismatch: {validation}'
            base.update(n_original_GB=len(part['radii']), n_MGB=len(np.unique(geometry['group_ids'])),
                largest_reference=local['largest_reference'], certification_bits=result['prediction']['bits_used'],
                precision_history=result['prediction']['precision_history'])
            save(directory / 'neighborhood.json', dict(groups=local['groups'], largest_reference=local['largest_reference']))
            save_npz(directory / 'fresh_partition.npz', **result['partition'])
            save_npz(directory / 'fresh_local.npz', raw_LOF=local['raw'], local_q=np.asarray([str(v) for v in local['local']]),
                membership=geometry['membership'], group_ids=geometry['group_ids'])
        assert identical and actual_auc == archived_auc, f'{method} score/order or AUC differs from main archive'
        score_path = directory / 'scores.npz'
        save_npz(score_path, scores=result['scores'], labels=labels, original_indices=indices,
                 **({'rank_keys': result['scores']} if method == 'GBFES' else {}))
        base.update(status='success', AUC=float(actual_auc), AUC_numerator=actual_auc.numerator,
            AUC_denominator=actual_auc.denominator, source_AUC_identical=True, full_scores_or_rank_keys_identical=True,
            score_array_sha256=array_sha(result['scores']), scores_file=str(score_path.relative_to(OUT)),
            scores_sha256=sha(score_path), independent_verification=validation,
            worker_total_seconds=(time.perf_counter_ns()-task_start)/1e9)
        save(directory / 'verification.json', validation)
    except Exception as error:
        signal.setitimer(signal.ITIMER_REAL, 0)
        base.update(status='timeout' if isinstance(error, TimeoutError) else
                    'out_of_memory' if isinstance(error, MemoryError) else 'failed',
                    reason=f'{type(error).__name__}: {error}', traceback=traceback.format_exc(),
                    scoring_elapsed_on_failure_seconds=(time.perf_counter_ns()-t0)/1e9 if t0 is not None else None)
        save(directory / 'failure.json', base)
    save(directory / 'measurement.json', base)
    print(json.dumps({k: base.get(k) for k in ('dataset', 'seed', 'method', 'status', 'seconds', 'AUC', 'reason')}), flush=True)
    return 0 if base['status'] == 'success' else 2


if __name__ == '__main__': sys.exit(main(sys.argv[1], int(sys.argv[2]), sys.argv[3]))
