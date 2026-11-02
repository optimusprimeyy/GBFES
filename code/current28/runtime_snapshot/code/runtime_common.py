"""Fixed-parameter runtime experiment; original scientific code is read-only."""
import csv
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parents[1]
BASE = OUT.parent
SOURCE = BASE / 'GBFES_testlabel_oracle82_20261031'
S63 = BASE / 'GBFES_section63_exploratory28_20261101'
DEPENDENCIES = [BASE / 'GBFES_rank_acceptance_20261025/dependencies',
                Path('/tmp/gbfes_diagnosis_deps'), BASE / 'revision_dependencies']
THREAD_VARIABLES = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                    'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                    'NUMBA_NUM_THREADS', 'BLIS_NUM_THREADS', 'FLINT_NUM_THREADS')
for name in THREAD_VARIABLES:
    os.environ[name] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.path[:0] = [str(p) for p in DEPENDENCIES]
import numpy as np
from scipy.stats import rankdata
from sklearn.preprocessing import MinMaxScaler

GiB = 2**30


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    def convert(item):
        if isinstance(item, np.ndarray): return item.tolist()
        if isinstance(item, np.generic): return item.item()
        if isinstance(item, (Fraction, Path)): return str(item)
        raise TypeError(type(item))
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=convert) + '\n')
    temporary.replace(path)


def load(path): return json.loads(Path(path).read_text())


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None: fields = list(dict.fromkeys(k for r in rows for k in r)) or ['status', 'reason']
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''): h.update(block)
    return h.hexdigest()


def array_sha(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def arrays(path):
    with np.load(path, allow_pickle=False) as z: return {k: z[k].copy() for k in z.files}


def save_npz(path, **values):
    with Path(path).open('wb') as f: np.savez_compressed(f, **values)


def independent_auc(labels, scores):
    assert labels.shape == scores.shape and np.isfinite(scores).all()
    assert set(np.unique(labels)) == {0, 1}
    n1 = int((labels == 1).sum()); n0 = len(labels) - n1
    ranks2 = np.rint(2 * rankdata(scores, method='average')).astype(np.int64)
    return Fraction(int(ranks2[labels == 1].sum()) - n1 * (n1 + 1), 2 * n1 * n0)


def restore_scaler(metadata, n_features):
    assert metadata['kind'] == 'minmax' and metadata['fit_scope'] == 'complete_test_batch'
    assert metadata['clip'] is False and metadata['columns'] == list(range(n_features))
    scaler = MinMaxScaler(clip=False)
    for name in ('scale_', 'min_', 'data_min_', 'data_max_', 'data_range_'):
        setattr(scaler, name, np.asarray(metadata[name], dtype=np.float64))
    scaler.n_samples_seen_ = int(metadata['n_samples_seen_'])
    scaler.n_features_in_ = n_features
    return scaler, np.ones(n_features, dtype=bool)


def apply_transform(raw, scaler, columns):
    # Frozen shallow adapter's boolean indexing/scatter preserves its array
    # layout and floating-point neighbor behavior. Statistics are NOT refitted.
    values = raw.copy()
    values[:, columns] = scaler.transform(raw[:, columns])
    return values


_NUMERICS = None
def numerics():
    global _NUMERICS
    if _NUMERICS is not None: return _NUMERICS
    sys.path.insert(0, str(SOURCE / 'code'))
    import run_common as source_common
    sys.path[:0] = [str(OUT / 'frozen/gbfes'), str(OUT / 'frozen/batch')]
    from variants import partition
    from gbfes_batch import geometry_from_partition
    from supplement_core import extended_local
    from native import CertifiedEngine
    import certified_order
    from flint import fmpq, ctx
    from pyod.models.lof import LOF
    if hasattr(ctx, 'threads'): ctx.threads = 1
    assert Path(certified_order.__file__).is_relative_to(OUT / 'frozen')
    _NUMERICS = dict(partition=partition, geometry=geometry_from_partition,
        local=extended_local, engine=CertifiedEngine, certified=certified_order,
        fmpq=fmpq, LOF=LOF, source_common=source_common, ctx=ctx)
    return _NUMERICS


def registry():
    paths = sorted(p for sub in ('code', 'frozen') for p in (OUT / sub).rglob('*')
                   if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
    paths += [OUT / p for p in ('protocol.json', 'environment.json', '最终28数据集清单.csv',
                               'task_plan.csv', 'source_asset_hashes.json')]
    paths += sorted((OUT / 'inputs').rglob('manifest.json'))
    files = [dict(file=str(p.relative_to(OUT)), sha256=sha(p)) for p in paths]
    fingerprint = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return dict(files=files, fingerprint=fingerprint)


def verify_frozen():
    expected = load(OUT / 'code_versions.json')
    assert registry() == expected, 'runtime code, protocol or input manifests changed'
    return expected['fingerprint']
