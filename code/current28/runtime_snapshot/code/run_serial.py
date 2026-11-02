"""Frozen alternating order. Only one scoring subprocess exists at a time."""
import collections
import subprocess
import sys
import time
from runtime_common import *


def main():
    version = verify_frozen()
    plan = read_csv(OUT / 'task_plan.csv'); records = []
    ps = subprocess.run(['ps', '-eo', 'pid,ppid,pcpu,etime,comm'], capture_output=True, text=True, check=True)
    (OUT / 'checks/processes_before_run.txt').write_text(ps.stdout)
    save(OUT / 'checks/run_started.json', dict(timestamp_unix=time.time(), version=version,
         coordinator_pid=os.getpid(), serial=True, max_scoring_workers=1))
    for task in plan:
        folder = OUT / 'tasks' / f"{task['dataset']}__{task['seed']}" / task['method']
        path = folder / 'measurement.json'
        if path.exists():
            # Restart can retain completed identical measurements without retrying
            # successful jobs to select favorable runtimes.
            result = load(path)
            assert result.get('version') == version and result['status'] == 'success'
        elif task['input_status'] != 'ready':
            result = dict(dataset=task['dataset'], seed=int(task['seed']), method=task['method'],
                          status='missing_input_or_parameters', version=version, reused=False)
            save(path, result)
        else:
            save(OUT / 'progress.json', dict(completed=len(records), expected=168, active=task,
                 status_counts=dict(collections.Counter(r['status'] for r in records)), timestamp_unix=time.time()))
            logfile = OUT / 'logs' / f"{task['sequence_id']:0>3}_{task['dataset']}__{task['seed']}__{task['method']}.log"
            with logfile.open('w') as log:
                try:
                    child = subprocess.run([sys.executable, '-B', str(OUT / 'code/measure.py'), task['dataset'], task['seed'], task['method']],
                        stdout=log, stderr=subprocess.STDOUT, timeout=3900, check=False, env=os.environ.copy())
                except subprocess.TimeoutExpired:
                    child = None
                if path.exists(): result = load(path)
                else:
                    result = dict(dataset=task['dataset'], seed=int(task['seed']), method=task['method'],
                        status='timeout' if child is None else 'out_of_memory' if child.returncode == -9 else 'worker_failed',
                        exit_code=None if child is None else child.returncode, version=version, reused=False,
                        reason='see worker log; no partial result accepted')
                    save(path, result)
        result['sequence_id'] = int(task['sequence_id'])
        result['table_order'] = int(task['table_order'])
        result['display_name'] = task['display_name']
        # Flatten only material measurement metadata for live status CSV.
        row = {k: v for k, v in result.items() if not isinstance(v, (dict, list))}
        records.append(row)
        write_csv(OUT / '逐次运行时间.csv', records)
        counts = dict(collections.Counter(r['status'] for r in records))
        save(OUT / 'progress.json', dict(completed=len(records), expected=168, active=None,
            status_counts=counts, latest={k: row.get(k) for k in ('dataset', 'seed', 'method', 'seconds', 'status')}, timestamp_unix=time.time()))
        print(json.dumps(dict(completed=len(records), **{k: row.get(k) for k in ('dataset', 'seed', 'method', 'seconds', 'status')})), flush=True)
        if result['status'] == 'failed':
            save(OUT / 'checks/diagnosis_required.json', dict(task=task, measurement=str(path), reason=result.get('reason'),
                 action='pause new formal measurements; diagnose input/code/numerics before aggregation'))
            raise RuntimeError(f"formal result needs diagnosis: {path}")
    save(OUT / 'checks/run_complete.json', dict(completed=len(records), expected=168, counts=counts,
         passed=len(records) == 168 and counts == {'success':168}, timestamp_unix=time.time(), serial=True, version=verify_frozen()))


if __name__ == '__main__': main()
