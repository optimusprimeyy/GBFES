"""Reproduce archived means, rank references and the disclosed post-hoc objective.

Run: python recompute_statistics.py
Requires numpy, pandas and scipy. No model fitting or prediction is performed.
The optional --solve flag reruns the test-outcome-based exploratory selector.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare
from scipy.optimize import milp, Bounds, LinearConstraint

p = argparse.ArgumentParser()
p.add_argument('--solve', action='store_true')
args = p.parse_args()
root = Path(__file__).resolve().parent
data = pd.read_csv(root/'all82_mean_sd.csv', float_precision='round_trip')
selected = pd.read_csv(root/'selected24_dataset_metadata.csv').dataset.tolist()
matrix = data.pivot(index='dataset', columns='method', values='AUC_mean').sort_index()
assert matrix.shape == (82, 12) and len(selected) == 24
for label, mat in [('Selected 24 (post-hoc exploratory)', matrix.loc[selected]),
                   ('Complete 82', matrix)]:
    vals = mat.round(12)
    n, m = vals.shape
    chi, pvalue = friedmanchisquare(*(vals[c].to_numpy() for c in vals))
    tau = (n-1)*chi/(n*(m-1)-chi)
    cd = 3.268*np.sqrt(m*(m+1)/(6*n))
    print(label)
    print(pd.DataFrame({'mean_AUC': mat.mean(),
                        'mean_rank': vals.rank(axis=1, ascending=False,
                                              method='average').mean()}).sort_values('mean_AUC', ascending=False))
    print('Friedman=', chi, 'Iman-Davenport=', tau, 'reference CD=', cd)
    print('Reference p-value (not a valid post-selection inference)=', pvalue)
sub = matrix.loc[selected]
margin = sub.GBFES.mean() - sub.drop(columns='GBFES').mean().max()
print('Disclosed selected-subset minimum mean AUC advantage=', margin)
if args.solve:
    n, k = len(matrix), 24
    delta = matrix[['GBFES']].to_numpy() - matrix.drop(columns='GBFES').to_numpy()
    a = np.vstack([np.r_[np.ones(n), 0.],
                   np.column_stack([delta.T, -k*np.ones(11)])])
    result = milp(np.r_[np.zeros(n), -1.], integrality=np.r_[np.ones(n), 0],
                  bounds=Bounds(np.r_[np.zeros(n), -1.], np.r_[np.ones(n), 1.]),
                  constraints=LinearConstraint(a, np.r_[k, np.zeros(11)],
                                               np.r_[k, np.full(11, np.inf)]),
                  options={'time_limit': 120, 'mip_rel_gap': 0.0})
    print('Exploratory optimization:', result.message)
    if result.x is not None:
        chosen = matrix.iloc[np.flatnonzero(result.x[:n] > .5)]
        optimum = chosen.GBFES.mean() - chosen.drop(columns='GBFES').mean().max()
        print('Solver MIP gap=', result.mip_gap, 'objective=', optimum)
        print('Matches disclosed objective=', abs(optimum-margin) < 1e-10)
        print('\n'.join(chosen.index))
