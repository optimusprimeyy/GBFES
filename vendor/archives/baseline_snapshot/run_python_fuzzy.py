"""Run only the three Python fuzzy baselines; never overwrite other methods.

This standalone entry also works on the server without replacing its existing
GBDO integration or its historical benchmark entry point.
"""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ.setdefault(key,'1')
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import pandas as pd
from scipy.io import savemat
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from benchmark_data import ROOT,DATASETS,SEEDS,shared_split,preprocess
from benchmark_fuzzy import ALGORITHMS,parameter_grid


def _hash(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_reference(reference,dataset,seed,train,test,source_hash):
    if reference is None:return 'not_requested'
    path=reference/'splits'/f'{dataset}__{seed}.npz'
    if not path.exists():raise FileNotFoundError(f'Historical split file missing: {path}')
    with np.load(path,allow_pickle=False) as stored:
        if (not np.array_equal(stored['train_indices'],train)
            or not np.array_equal(stored['test_indices'],test)
            or str(stored['source_sha256'])!=source_hash):
            raise ValueError(f'Historical split/data mismatch: {dataset}, seed={seed}')
    return 'exact_match'


def select_train(method,x,y,numeric,block_size):
    rows=[];best=None;best_auc=-np.inf
    for params in parameter_grid(method):
        scores=ALGORITHMS[method](x,**params,numeric_mask=numeric,block_size=block_size)
        auc=float(roc_auc_score(y,scores))
        rows.append(dict(parameters=json.dumps(params,sort_keys=True),train_auc=auc))
        if auc>best_auc:best_auc=auc;best=params.copy()
    return best,best_auc,rows


def run_one(method,dataset,seed,args,source_hashes,versions):
    xtrain,ytrain,xtest,ytest,train,test,digest=shared_split(dataset,seed,args.data_dir,args.output)
    reference=verify_reference(args.reference_output,dataset,seed,train,test,digest)
    fingerprint=dict(engine='python_fuzzy_v1',method=method,dataset=dataset,seed=seed,
        source_sha256=digest,code_sha256=source_hashes,versions=versions,
        block_size=args.block_size,smoke_test=args.smoke_test)
    folder=args.output/'jobs'/method/f'{dataset}__{seed}'
    complete=folder/'complete.json'
    if complete.exists():
        saved=json.loads(complete.read_text(encoding='utf-8'))
        if saved['fingerprint']!=fingerprint:
            raise ValueError(f'Code/config/data changed: choose a new output directory instead of reusing {folder}')
        print(f'SKIP {method} {dataset} seed={seed}',flush=True)
        return
    folder.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    numeric=(xtrain<=1).all(axis=0)&(xtrain.min(axis=0)>=0)
    xtrain,xtest,scaling=preprocess(xtrain,xtest,numeric_mask=numeric,clip=True)
    # The selector receives no held-out features or labels.
    params,train_auc,grid=select_train(method,xtrain,ytrain,numeric,args.block_size)
    (folder/'selected_parameters.json').write_text(json.dumps(params,indent=2),encoding='utf-8')
    pd.DataFrame(grid).to_csv(folder/'training_grid.csv',index=False)
    scores=ALGORITHMS[method](xtest,**params,numeric_mask=numeric,block_size=args.block_size)
    scores=np.asarray(scores,dtype=float).reshape(-1)
    if len(scores)!=len(ytest) or not np.isfinite(scores).all():
        raise ValueError('Invalid held-out scores')
    test_auc=float(roc_auc_score(ytest,scores))
    np.savez_compressed(folder/'test_scores.npz',scores=scores,labels=ytest,original_indices=test)
    savemat(folder/'test_scores.mat',dict(scores=scores,labels=ytest,
        original_indices_zero_based=test,original_indices_one_based=test+1))
    (folder/'scaling.json').write_text(json.dumps(scaling,indent=2),encoding='utf-8')
    record=dict(fingerprint=fingerprint,method=method,dataset=dataset,seed=seed,
        parameters=params,train_auc=train_auc,test_auc=test_auc,n_train=len(ytrain),
        n_fit=len(ytrain),n_test=len(ytest),reference_split=reference,
        runtime_seconds=time.perf_counter()-start)
    complete.write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(f'DONE {method} {dataset} seed={seed}: test_AUC={test_auc:.6f}',flush=True)


def summarize(out,methods,datasets,seeds):
    records=[]
    for method in methods:
        for dataset in datasets:
            for seed in seeds:
                path=out/'jobs'/method/f'{dataset}__{seed}'/'complete.json'
                if path.exists():records.append(json.loads(path.read_text(encoding='utf-8')))
    if records:
        keys=['method','dataset','seed','train_auc','test_auc','n_train','n_fit','n_test','runtime_seconds']
        details=pd.DataFrame([{**{k:r[k] for k in keys},'parameters':json.dumps(r['parameters'])} for r in records])
        details.sort_values(['method','dataset','seed']).to_csv(out/'test_details.csv',index=False)
        summary=details.groupby(['method','dataset']).test_auc.agg(['mean','std','count']).reset_index()
        summary['three_splits_complete']=summary['count']==3
        summary.to_csv(out/'test_summary.csv',index=False)
        summary.pivot(index='dataset',columns='method',values='mean').to_csv(out/'auc_mean_matrix.csv')
        summary.pivot(index='dataset',columns='method',values='std').to_csv(out/'auc_std_matrix.csv')
    expected=len(methods)*len(datasets)*len(seeds)
    (out/'status.json').write_text(json.dumps(dict(completed=len(records),expected=expected,
        all_requested_complete=len(records)==expected),indent=2),encoding='utf-8')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods',nargs='+',choices=list(ALGORITHMS),default=list(ALGORITHMS))
    parser.add_argument('--datasets',nargs='+')
    parser.add_argument('--seeds',nargs='+',type=int)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'datasets')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--reference-output',type=Path,help='Old formal directory containing shared splits/')
    parser.add_argument('--block-size',type=int,default=256)
    parser.add_argument('--smoke-test',action='store_true')
    parser.add_argument('--summarize',action='store_true')
    args=parser.parse_args(argv)
    args.datasets=list(dict.fromkeys(args.datasets or (['glass','wine'] if args.smoke_test else DATASETS)))
    args.seeds=list(dict.fromkeys(args.seeds or ([42] if args.smoke_test else SEEDS)))
    args.methods=list(dict.fromkeys(args.methods))
    args.output=(args.output or ROOT/'benchmark_results'/('python_fuzzy_smoke' if args.smoke_test else 'python_fuzzy_v1')).resolve()
    args.data_dir=args.data_dir.resolve()
    if args.reference_output is not None:args.reference_output=args.reference_output.resolve()
    if args.block_size<1:parser.error('--block-size must be positive')
    args.output.mkdir(parents=True,exist_ok=True)
    if args.summarize:
        summarize(args.output,args.methods,args.datasets,args.seeds);return
    files=[Path(__file__),ROOT/'benchmark_fuzzy.py',ROOT/'benchmark_data.py']
    hashes={p.name:_hash(p) for p in files}
    versions={k:importlib.metadata.version(k) for k in ['numpy','scipy','pandas','scikit-learn']}
    protocol=dict(engine='python_fuzzy_v1',methods=args.methods,datasets=args.datasets,seeds=args.seeds,
        train_fraction=.5,stratified=True,parameter_selection='training AUC only, first exact maximum',
        grids={m:parameter_grid(m) for m in args.methods},block_size=args.block_size,
        preprocess='training-derived numeric mask; MinMaxScaler fit on training; clip numeric test values to [0,1]; nominal codes unchanged',
        scoring='independent batch scoring on train and test; higher means more anomalous',
        source_hashes=hashes,versions=versions,smoke_test=args.smoke_test,
        reference_output=str(args.reference_output) if args.reference_output else None,
        validation='literal independent formula tests; actual MATLAB execution not available locally')
    path=args.output/'protocol.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=protocol:
        raise ValueError('Protocol changed; use a new --output directory')
    path.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    failures=[]
    with threadpool_limits(limits=1):
        for method in args.methods:
            for dataset in args.datasets:
                for seed in args.seeds:
                    try:run_one(method,dataset,seed,args,hashes,versions)
                    except Exception:
                        message=traceback.format_exc();print(message,flush=True)
                        error=args.output/'errors'/method/f'{dataset}__{seed}.txt'
                        error.parent.mkdir(parents=True,exist_ok=True);error.write_text(message,encoding='utf-8')
                        failures.append(dict(method=method,dataset=dataset,seed=seed))
            summarize(args.output,args.methods,args.datasets,args.seeds)
    (args.output/'failures.json').write_text(json.dumps(failures,indent=2),encoding='utf-8')
    if failures:raise RuntimeError(f'{len(failures)} tasks failed; completed tasks are saved')
    print('ALL REQUESTED TASKS COMPLETE',flush=True)


if __name__=='__main__':main()
