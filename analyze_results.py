"""Recompute archived metrics, paired differences and scoring-time summaries."""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from utils.records import read_csv, write_csv, save_json

ROOT = Path(__file__).resolve().parent

def analyze(experiment):
    experiment = Path(experiment).resolve()
    config = json.loads((experiment / 'config.json').read_text(encoding='utf-8-sig'))
    rows = read_csv(experiment / 'comparison/run_details.csv')
    groups = defaultdict(list)
    by_key = {}
    for row in rows:
        key = (row['dataset'], int(row['seed']), row['method'])
        if key in by_key:
            raise ValueError(f'Duplicate run: {key}')
        if row['status'] != 'success':
            raise ValueError(f'Incomplete archived run: {key}')
        by_key[key] = float(row['test_AUC'])
        groups[(row['dataset'], row['method'])].append(by_key[key])
    expected = {(ds, seed, method) for ds in config['datasets']
                for seed in config['split_seeds'] for method in config['methods']}
    if set(by_key) != expected:
        raise ValueError('Archived method/dataset/seed coverage differs from config')
    mean_table = {r['dataset']: r for r in read_csv(experiment / 'comparison/auc_mean.csv')}
    sd_table = {r['dataset']: r for r in read_csv(experiment / 'comparison/auc_std.csv')}
    summaries = []
    for (dataset, method), values in sorted(groups.items()):
        mean, sd = statistics.mean(values), statistics.stdev(values)
        if abs(mean - float(mean_table[dataset][method])) > 1e-12:
            raise ValueError(f'Mean mismatch: {dataset}/{method}')
        if abs(sd - float(sd_table[dataset][method])) > 1e-12:
            raise ValueError(f'Sample SD mismatch: {dataset}/{method}')
        summaries.append(dict(dataset=dataset, method=method, n_runs=len(values),
                              mean_AUC=mean, sample_std_AUC=sd))
    paired = []
    for dataset in config['datasets']:
        for method in config['methods']:
            if method == 'GBFES':
                continue
            differences = [by_key[(dataset, seed, 'GBFES')] - by_key[(dataset, seed, method)]
                           for seed in config['split_seeds']]
            paired.append(dict(dataset=dataset, comparator=method, n_pairs=len(differences),
                               mean_GBFES_minus_comparator=statistics.mean(differences),
                               sample_std_paired_difference=statistics.stdev(differences)))
    times = defaultdict(list)
    for row in read_csv(experiment / 'runtime/run_runtime.csv'):
        if row['status'] != 'success':
            raise ValueError('Runtime archive contains an unsuccessful measurement')
        times[(row['dataset'], row['method'])].append(int(row['elapsed_ns']) / 1e9)
    runtime = []
    for (dataset, method), values in sorted(times.items()):
        if len(values) != len(config['split_seeds']):
            raise ValueError(f'Incomplete runtime measurements: {dataset}/{method}')
        runtime.append(dict(dataset=dataset, method=method, n_runs=len(values),
                            mean_seconds=statistics.mean(values),
                            sample_std_seconds=statistics.stdev(values)))
    output = experiment / 'summary'
    write_csv(output / 'dataset_metrics.csv', summaries)
    write_csv(output / 'paired_differences.csv', paired)
    write_csv(output / 'runtime_summary.csv', runtime)
    macro = [dict(method=method, mean_AUC=statistics.mean(
        float(mean_table[ds][method]) for ds in config['datasets']))
        for method in config['methods']]
    write_csv(output / 'macro_AUC.csv', macro)
    report = dict(status='passed', datasets=len(config['datasets']), methods=len(config['methods']),
                  archived_runs=len(rows), runtime_measurements=sum(map(len, times.values())),
                  mean_sd_verified=True, output=str(output),
                  scope='Archived-record analysis only; no models trained and no new independent evaluation.')
    save_json(output / 'analysis_report.json', report)
    return report

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, default=ROOT / 'results/paper28')
    args = parser.parse_args()
    print(json.dumps(analyze(args.experiment), indent=2))
