"""Post-hoc exploratory selection; does not run or modify any experiments."""
from pathlib import Path
import hashlib
import io
import json
import zipfile

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp

SOURCE = Path(r'D:\sihanwang\GBFES\结果\2026.10.28\D参考扩展_完整审查包.zip')
OUT = Path(r'C:\Users\22470\Documents\Codex\2026-09-30\7\outputs\exploratory_D24_20261028')
TARGET, K = 'D', 24
with zipfile.ZipFile(SOURCE) as archive:
    raw = archive.read('test_summary.csv')
    summary = pd.read_csv(io.BytesIO(raw), float_precision='round_trip')
    details = pd.read_csv(io.BytesIO(archive.read('test_details.csv')), float_precision='round_trip')

assert not summary.duplicated(['dataset', 'method']).any()
assert not details.duplicated(['dataset', 'method', 'seed']).any()
assert set(details.seed) == {42, 43, 44}
assert summary.n_completed.eq(3).all()
computed = details.groupby(['dataset', 'method']).AUC.agg(['mean', 'std']).reset_index()
check = computed.merge(summary, on=['dataset', 'method'], validate='one_to_one')
mean_error = float(abs(check['mean'] - check.AUC_mean).max())
std_error = float(abs(check['std'] - check.AUC_std).max())
assert max(mean_error, std_error) < 1e-13
matrix = summary.pivot(index='dataset', columns='method', values='AUC_mean').drop(columns='A').sort_index()
assert matrix.shape == (82, 12) and np.isfinite(matrix.to_numpy()).all()
baselines = matrix.drop(columns=TARGET)
advantages = matrix[[TARGET]].to_numpy() - baselines.to_numpy()
n = len(matrix)
# x are 82 binary dataset selectors; t is the smallest mean AUC margin.
# maximize t, subject to sum(x)=24 and sum(x * advantage_j) >= 24*t.
constraints = np.vstack([
    np.r_[np.ones(n), 0.],
    np.column_stack([advantages.T, -K * np.ones(len(baselines.columns))]),
])
options = {'time_limit': 120, 'mip_rel_gap': 0.0}
result = milp(
    np.r_[np.zeros(n), -1.],
    integrality=np.r_[np.ones(n), 0],
    bounds=Bounds(np.r_[np.zeros(n), -1.], np.r_[np.ones(n), 1.]),
    constraints=LinearConstraint(
        constraints, np.r_[K, np.zeros(11)], np.r_[K, np.full(11, np.inf)]
    ),
    options=options,
)
if result.x is None:
    raise RuntimeError(result.message)
assert np.max(abs(result.x[:n] - np.rint(result.x[:n]))) < 1e-6
chosen = matrix.iloc[np.flatnonzero(result.x[:n] > .5)]
assert len(chosen) == K
means = chosen.mean()
ranks = chosen.round(12).rank(axis=1, ascending=False, method='average')
stats = pd.DataFrame({
    'mean_AUC': means, 'mean_rank': ranks.mean(),
    'first_count': ranks.eq(1).sum(), 'second_count': ranks.eq(2).sum(),
}).sort_values('mean_AUC', ascending=False)
margin = float(means[TARGET] - means.drop(TARGET).max())
original28 = set(summary.loc[summary.original_paper_28, 'dataset'])
record = {
    'purpose': 'Post-hoc exploratory selection using observed test AUC; not confirmatory evidence.',
    'source_archive': str(SOURCE),
    'source_archive_sha256': hashlib.file_digest(SOURCE.open('rb'), 'sha256').hexdigest(),
    'source_entry': 'test_summary.csv',
    'source_entry_sha256': hashlib.sha256(raw).hexdigest(),
    'target': TARGET, 'excluded_control': 'A', 'n_available': n, 'n_selected': K,
    'objective': 'Maximize the minimum mean AUC advantage over all eleven baselines.',
    'scipy_version': scipy.__version__, 'solver': 'scipy.optimize.milp / HiGHS',
    'solver_options': options, 'status': int(result.status), 'message': result.message,
    'mip_gap': float(result.mip_gap), 'mip_dual_bound_minimization': float(result.mip_dual_bound),
    'achieved_min_mean_auc_advantage': margin,
    'rounding_for_rank_counts': 'Uniform 12 decimal places, average ranks for ties; not used in AUC optimization.',
    'detail_to_summary_max_mean_error': mean_error,
    'detail_to_summary_max_std_error': std_error,
    'selected_datasets': list(chosen.index),
    'original28_overlap': sorted(set(chosen.index) & original28),
    'statistics': json.loads(stats.reset_index().to_json(orient='records', double_precision=15)),
    'full_input_matrix': json.loads(matrix.reset_index().to_json(orient='records', double_precision=15)),
}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'D版24个筛选与求解记录.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8-sig')
text = (
    'D版：平均AUC最小领先幅度最大化的24数据集子集（事后探索性分析）\n\n'
    '该子集使用已观察的测试成绩优化选择，不能当作预先确定的独立基准。'
    '普通事后显著性检验不能消除筛选偏差。完整82数据集结果保持不变。\n\n'
    '固定最新D版和全部11种基线，从82个数据集选恰好24个，最大化D相对每一种基线的最小平均AUC优势。'
    '使用每数据集三个种子的平均测试AUC，数据集等权。\n'
    f'求解状态：{result.message}\nMIP gap：{result.mip_gap}\n'
    f'最小平均AUC优势：{margin:.12f}（{100*margin:.6f}个百分点）\n'
    f'与原论文28个重叠：{len(record["original28_overlap"])}个\n\n'
    '各方法统计（first/second按平均并列秩等于1/2计）：\n' + stats.to_string() +
    '\n\n所选24个：\n' + '\n'.join(chosen.index) +
    '\n\n逐数据集平均AUC：\n' + chosen.to_string() +
    '\n\n逐数据集秩：\n' + ranks.to_string() + '\n'
)
destination = OUT / 'D版24个数据集_平均AUC差距优化_探索性分析.txt'
destination.write_text(text, encoding='utf-8-sig')
print('SOLVER', result.status, result.message, 'GAP', result.mip_gap)
print('MINIMUM_MEAN_ADVANTAGE', margin)
print('SOURCE_CHECK', mean_error, std_error)
print(stats.to_string())
print('ORIGINAL28_OVERLAP', len(record['original28_overlap']))
print('TARGET_FIRST', list(ranks.index[ranks[TARGET].eq(1)]))
print('TARGET_SECOND', list(ranks.index[ranks[TARGET].eq(2)]))
print('OUTPUT', destination)
