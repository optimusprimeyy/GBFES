"""Independent post-measurement audit and section6.5 materials; no scoring."""
import collections
from fractions import Fraction
import json
from pathlib import Path
import statistics
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from runtime_common import *


def pair_count_auc(labels, scores):
    # Separate implementation from worker's rank-sum and frozen engine AUC.
    order = np.argsort(scores, kind='stable'); y = labels[order]; s = scores[order]
    negative_before = 0; doubled_concordant = 0; i = 0
    while i < len(s):
        j = i+1
        while j < len(s) and s[j] == s[i]: j += 1
        n1 = int((y[i:j] == 1).sum()); n0 = j-i-n1
        doubled_concordant += n1 * (2*negative_before+n0)
        negative_before += n0; i = j
    return Fraction(doubled_concordant, 2*int((y == 1).sum())*int((y == 0).sum()))


def tex_escape(text):
    return text.replace('\\', r'\textbackslash{}').replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')


def main():
    assert load(OUT / 'checks/run_complete.json')['completed'] == 168
    version = verify_frozen(); scope = read_csv(OUT / '最终28数据集清单.csv')
    plan = read_csv(OUT / 'task_plan.csv'); detailed = []; checks = []; pairs = []; summary = []
    measurements = {}; last_end = None; intervals_nonoverlapping = True
    for task in plan:
        ds, seed, method = task['dataset'], int(task['seed']), task['method']
        folder = OUT / 'tasks' / f'{ds}__{seed}' / method
        record = load(folder / 'measurement.json')
        assert record['version'] == version
        row = {k: v for k, v in record.items() if not isinstance(v, (dict, list))}
        row.update(sequence_id=int(task['sequence_id']), table_order=int(task['table_order']), display_name=task['display_name'])
        if record['status'] == 'success':
            assert record['end_perf_counter_ns']-record['start_perf_counter_ns'] == record['elapsed_ns']
            assert record['seconds'] == record['elapsed_ns']/1e9
            assert record['elapsed_ns'] > 0 and record['seconds'] <= 3600
            assert record['peak_RSS_bytes'] >= record['baseline_RSS_bytes'] and record['memory_high_water_reset']
            assert not record['cached_scoring_structures_used'] and not record['reused']
            assert record['threads'] == 1 and record['CPU_affinity'] == load(OUT / 'protocol.json')['worker_cpu_affinity']
            assert all(pool['num_threads'] == 1 for pool in record['threadpools'])
            assert record['warmup']['synthetic_seed'] == 70923 and not record['warmup']['actual_task_structures_warmed']
            if last_end is not None: intervals_nonoverlapping &= last_end <= record['start_perf_counter_ns']
            last_end = record['end_perf_counter_ns']
            scores_path = OUT / record['scores_file']; assert sha(scores_path) == record['scores_sha256']
            scores = arrays(scores_path); assert array_sha(scores['scores']) == record['score_array_sha256']
            manifest = load(OUT / 'inputs' / f'{ds}__{seed}' / 'manifest.json')
            original = arrays(OUT / 'inputs' / f'{ds}__{seed}' / f'{method}_reference_scores.npz')
            assert np.array_equal(scores['original_indices'], original['original_indices'])
            assert np.array_equal(scores['labels'], original['labels'])
            expected_scores = original['rank_keys'] if method == 'GBFES' else original['scores']
            assert np.array_equal(scores['scores'], expected_scores)
            if method == 'GBFES': assert np.array_equal(scores['rank_keys'], original['rank_keys'])
            a = pair_count_auc(scores['labels'], scores['scores'])
            b = independent_auc(scores['labels'], scores['scores'])
            assert a == b == Fraction(record['AUC_numerator'], record['AUC_denominator'])
            assert a == Fraction(manifest['sources'][method]['AUC_numerator'], manifest['sources'][method]['AUC_denominator'])
            assert all(v is True for k, v in record['independent_verification'].items() if isinstance(v, bool) and k != 'reference_checks_inside_timer')
            assert not record['independent_verification']['reference_checks_inside_timer']
            row.update(seconds=f"{record['seconds']:.4f}", peak_RSS_MiB=f"{record['peak_RSS_bytes']/2**20:.4f}",
                baseline_RSS_MiB=f"{record['baseline_RSS_bytes']/2**20:.4f}",
                peak_RSS_increase_MiB=f"{record['peak_RSS_increase_bytes']/2**20:.4f}", AUC=f'{float(a):.15g}')
            checks.append(dict(dataset=ds, seed=seed, method=method, status='passed', independent_AUC=str(a),
                original_indices_and_labels_identical=True, all_scores_or_ranks_identical=True, native_score_direction_preserved=True,
                exact_time_recalculated=True, single_thread_verified=True, memory_reset_verified=True))
        detailed.append(row); measurements[(ds, seed, method)] = record
    assert intervals_nonoverlapping, 'formal scoring intervals overlap'
    # Delivery CSV alphabetical dataset order, then seed; sequence_id retains
    # actual alternating execution order instead of silently sorting it away.
    detailed.sort(key=lambda r: (r['dataset'], int(r['seed']), {'LOF':0,'GBFES':1}[r['method']]))
    write_csv(OUT / '逐次运行时间.csv', detailed)
    write_csv(OUT / 'checks/独立逐次核验.csv', checks)
    fields = ['table_order', 'dataset', 'display_name', 'GBFES_completed', 'LOF_completed',
              'GBFES_mean_seconds', 'GBFES_sample_std_seconds', 'LOF_mean_seconds', 'LOF_sample_std_seconds',
              'GBFES_over_LOF_ratio', 'faster_method', 'GBFES_AUC_mean', 'LOF_AUC_mean',
              'GBFES_peak_RSS_MiB_max', 'LOF_peak_RSS_MiB_max']
    numerical = []
    for r in scope:
        ds = r['dataset']; values = {}
        for method in ('GBFES', 'LOF'):
            records = [measurements[(ds, seed, method)] for seed in (42,43,44)]
            valid = [x for x in records if x['status'] == 'success']
            values[method] = dict(n=len(valid), mean=statistics.mean(x['seconds'] for x in valid) if valid else None,
                std=statistics.stdev(x['seconds'] for x in valid) if len(valid)>1 else None,
                auc=statistics.mean(x['AUC'] for x in valid) if valid else None,
                peak=max((x['peak_RSS_bytes'] for x in valid), default=0)/2**20)
        g, l = values['GBFES'], values['LOF']
        both_complete = g['n'] == l['n'] == 3
        ratio = g['mean']/l['mean'] if both_complete else None
        faster = ('GBFES' if g['mean'] < l['mean'] else 'LOF' if l['mean'] < g['mean'] else 'tie') if both_complete else 'incomplete'
        numeric = dict(table_order=int(r['table_order']), dataset=ds, display_name=r['display_name'],
            GBFES_completed=g['n'], LOF_completed=l['n'], GBFES_mean_seconds=g['mean'], GBFES_sample_std_seconds=g['std'],
            LOF_mean_seconds=l['mean'], LOF_sample_std_seconds=l['std'], GBFES_over_LOF_ratio=ratio,
            faster_method=faster, GBFES_AUC_mean=g['auc'], LOF_AUC_mean=l['auc'],
            GBFES_peak_RSS_MiB_max=g['peak'], LOF_peak_RSS_MiB_max=l['peak'])
        numerical.append(numeric)
        summary.append({k: f'{v:.4f}' if isinstance(v, float) and k not in ('GBFES_AUC_mean', 'LOF_AUC_mean') else v
                        for k, v in numeric.items()})
        for seed in (42,43,44):
            gr, lr = [measurements[(ds, seed, m)] for m in ('GBFES','LOF')]
            if gr['status'] == lr['status'] == 'success':
                pairs.append(dict(table_order=r['table_order'], dataset=ds, display_name=r['display_name'], seed=seed,
                    GBFES_seconds=f"{gr['seconds']:.4f}", LOF_seconds=f"{lr['seconds']:.4f}",
                    GBFES_over_LOF_ratio=f"{gr['seconds']/lr['seconds']:.4f}",
                    GBFES_elapsed_ns=gr['elapsed_ns'], LOF_elapsed_ns=lr['elapsed_ns']))
    write_csv(OUT / '逐数据集_运行时间均值标准差及耗时比.csv', summary, fields)
    write_csv(OUT / '逐种子_配对耗时比.csv', pairs)
    complete = [r for r in numerical if r['GBFES_completed'] == r['LOF_completed'] == 3]
    n_complete = len(complete)
    gm = statistics.mean(r['GBFES_mean_seconds'] for r in complete)
    lm = statistics.mean(r['LOF_mean_seconds'] for r in complete)
    ratio = gm/lm
    faster_counts = dict(collections.Counter(r['faster_method'] for r in complete))
    statuses = dict(collections.Counter(r['status'] for r in detailed))
    macros = [dict(method=m, common_complete_datasets=n_complete, expected_datasets=28,
        measurements=sum(measurements[(r['dataset'],s,m)]['status'] == 'success' for r in complete for s in (42,43,44)),
        equal_weight_mean_seconds=f'{v:.4f}', exact_equal_weight_mean_seconds=v, unit='seconds',
        GBFES_over_LOF_macro_mean_ratio=f'{ratio:.4f}') for m,v in (('GBFES',gm),('LOF',lm))]
    write_csv(OUT / '总体平均运行时间.csv', macros)
    excluded = [r for r in detailed if r['status'] != 'success']
    write_csv(OUT / '缺失超时与失败.csv', excluded,
        None if excluded else ['dataset','seed','method','status','reason'])
    write_csv(OUT / '复用记录.csv', [dict(source=r['source'], reused=False, reason=r['reason'])
        for r in load(OUT / 'checks/reuse_inventory.json')['examined']])
    result = dict(passed=len(checks)==168 and statuses == {'success':168} and n_complete==28,
        expected_measurements=168, status_counts=statuses, source_identical_measurements=len(checks),
        datasets_with_both_methods_three_runs=n_complete, common_paired_seed_count=len(pairs),
        GBFES_equal_dataset_mean_seconds=gm, LOF_equal_dataset_mean_seconds=lm,
        GBFES_over_LOF_macro_mean_ratio=ratio,
        mean_of_dataset_ratios=statistics.mean(r['GBFES_over_LOF_ratio'] for r in complete),
        median_of_dataset_ratios=statistics.median(r['GBFES_over_LOF_ratio'] for r in complete),
        faster_dataset_counts=faster_counts,
        GBFES_macro_AUC=statistics.mean(r['GBFES_AUC_mean'] for r in complete),
        LOF_macro_AUC=statistics.mean(r['LOF_AUC_mean'] for r in complete),
        interval_order_and_no_overlap_verified=intervals_nonoverlapping,
        no_parameter_search=True, no_scoring_cache=True, reused_measurements=0, newly_measured=sum(r['status']=='success' for r in detailed),
        version=version, timestamp_unix=time.time())
    save(OUT / 'checks/summary.json', result)
    # Six-column left/right layout,14datasets in each panel.
    table = [r'% Requires \usepackage{booktabs}. Values are seconds; sample SD uses ddof=1.',
        r'\begin{table*}[t]', r'\centering', r'\small',
        r'\caption{Execution runtime in seconds (mean $\pm$ sample standard deviation over seeds 42, 43, and 44). The archived parameters were selected using complete test labels; parameter selection is excluded from timing. Both methods include the archived preprocessing transform and fresh test-batch scoring. GBFES also includes its required certified ordering.}',
        r'\label{tab:execution-runtime}', r'\begin{tabular}{lrr|lrr}', r'\toprule',
        r'Dataset & LOF & GBFES & Dataset & LOF & GBFES \\', r'\midrule']
    def cells(r):
        items = [tex_escape(r['display_name'])]
        for m in ('LOF','GBFES'):
            if r[m+'_completed'] != 3: items.append(r'--'); continue
            text = f"{r[m+'_mean_seconds']:.4f} \\pm {r[m+'_sample_std_seconds']:.4f}"
            items.append('$'+text+'$')
        return ' & '.join(items)
    for left, right in zip(numerical[:14], numerical[14:]): table.append(cells(left)+' & '+cells(right)+r' \\')
    table += [r'\midrule', f'Mean (28 datasets) & {lm:.4f} & {gm:.4f} & '+
              r'\multicolumn{3}{l}{GBFES/LOF: '+f'{ratio:.4f}'+r'$\times$} \\',
              r'\bottomrule', r'\end{tabular}', r'\end{table*}', '']
    (OUT / '第6_5节_左右两栏运行时间表.tex').write_text('\n'.join(table))
    paragraph = (
        '\\subsection{Execution Runtime Analysis}\n'
        'We measured the fixed-parameter test-batch scoring cost of the frozen GBFES implementation and PyOD 2.0.6 LOF on the 28 post hoc selected datasets. '
        'For each dataset, we reused the archived test indices, sample order, and preprocessing statistics for seeds 42, 43, and 44. '
        'The parameters had been selected using complete test labels in the main comparison; no parameter search was repeated or timed. '
        'The preprocessing transformation was included for both methods, whereas restoring its statistics, loading inputs, warm-up, AUC calculation, reference validation, and file export were excluded. '
        'GBFES rebuilt all granular balls and merged groups, performed nearest-group extension and local LOF, computed GRFE and fusion at the archived actual bandwidth, and produced the required certified ordering. '
        'LOF fitted the full test batch using its archived selected neighborhood size and returned anomaly scores. '
        'Both methods ran serially on the same CPU core with all numerical thread limits set to one. Each measurement used a fresh process after the same fixed synthetic warm-up. '
        f'All 168 measurements completed within the 60-minute limit, and all anomaly scores or certified rankings and AUC values matched the main archives. '
        f'With equal weight for each dataset, mean runtimes were {gm:.4f}~s for GBFES and {lm:.4f}~s for LOF, yielding a ratio of {ratio:.4f}. '
        f"LOF was faster on {faster_counts.get('LOF',0)} of {n_complete} datasets. "
        'These measurements characterize this frozen implementation, including its numerical certification cost; they do not establish a runtime advantage for GBFES. '
        'The table reports means and sample standard deviations across the three archived splits, rather than repeated timing trials on an identical input.\n')
    (OUT / '第6_5节_可复制英文段落.tex').write_text(paragraph)
    save(OUT / 'analysis/summary_numerical.json', numerical)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
