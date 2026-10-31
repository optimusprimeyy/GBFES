"""Unified revision benchmark. Run --help for preparation and smoke checks."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ.setdefault(key,'1')
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.io import savemat, loadmat
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from benchmark_data import ROOT, DATASETS, SEEDS, shared_split, preprocess
from benchmark_shallow import candidates, prepare_scorer

DEEP=['MCM','NeuTraL','Disent','DRL']
MATLAB=['FGAS','WFRDA','MFGAD']
METHODS=['LOF','FGAS','WFRDA','MFGAD','MCM','NeuTraL','GBMOD','Disent','DRL','GBDO','MGBOD','GBFES']


def code_hash():
    sources=[p for p in ROOT.rglob('*') if p.suffix in ['.py','.m','.yml','.yaml']
        and not any(part.startswith(('_protocol_backup','benchmark_results','__pycache__'))
                    for part in p.relative_to(ROOT).parts)]
    digest=hashlib.sha256()
    for path in sorted(sources):
        digest.update(str(path.relative_to(ROOT)).encode('utf-8'));digest.update(path.read_bytes())
    return digest.hexdigest()


def valid_scores(values,n):
    values=np.asarray(values,dtype=float).reshape(-1)
    if len(values)!=n or not np.isfinite(values).all():
        raise ValueError(f'Expected {n} finite scores; got {len(values)}')
    return values


def select_parameters(score_train,grid,train_labels):
    # Deliberately accepts no test features, scores or labels.
    rows=[];best=None;best_auc=-np.inf
    for params in grid:
        values=valid_scores(score_train(params),len(train_labels))
        auc=float(roc_auc_score(train_labels,values))
        rows.append(dict(parameters=json.dumps(params,sort_keys=True),train_auc=auc))
        if auc>best_auc:
            best_auc=auc;best=dict(params)
    return best,best_auc,rows


def execute_job(method,dataset,seed,args):
    folder=args.output/'jobs'/method/f'{dataset}__{seed}'
    xtrain,ytrain,xtest,ytest,train_indices,test_indices,data_hash=shared_split(
        dataset,seed,args.data_dir,args.output)
    fingerprint=dict(method=method,dataset=dataset,split_seed=seed,data_sha256=data_hash,
        code_sha256=code_hash(),smoke_test=args.smoke_test,device=args.device,gbfes_ablation=args.gbfes_ablation,
        neural_epochs=1 if args.smoke_test else 200,protocol_version=1)
    complete=folder/'complete.json'
    if complete.exists():
        prior=json.loads(complete.read_text(encoding='utf-8'))
        if prior['fingerprint']!=fingerprint:
            raise ValueError(f'Existing result has different code/configuration: {folder}; choose a new --output')
        print(f'SKIP {method} {dataset} {seed}',flush=True);return
    folder.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    if method in DEEP:
        normal=ytrain==0
        # Preserve neural standardization but fit only on normal training samples.
        xtrain,xtest,scaling=preprocess(xtrain,xtest,'standard',fit_mask=normal)
        from benchmark_deep import fit_model
        model,score,config=fit_model(method,xtrain[normal],seed+10000,
            device=args.device,epochs=1 if args.smoke_test else None)
        params=config;train_auc=None;rows=[]
        (folder/'selected_parameters.json').write_text(json.dumps(params,indent=2),encoding='utf-8')
        import torch
        torch.save(dict(state_dict=model.state_dict(),config=config),folder/'model.pt')
        test_scores=valid_scores(score(xtest),len(ytest))
        fit_count=int(normal.sum())
    elif method in MATLAB:
        numeric=(xtrain<=1).all(axis=0)&(xtrain.min(axis=0)>=0)
        xtrain,xtest,scaling=preprocess(xtrain,xtest,numeric_mask=numeric,clip=True)
        executable=args.matlab_executable or shutil.which('matlab')
        if not executable:
            raise RuntimeError(f'{method} requires MATLAB. Use --matlab-executable or run run_benchmark_matlab from MATLAB.')
        input_file=folder/'matlab_input.mat';output_file=folder/'matlab_output.mat'
        savemat(input_file,dict(x_train=xtrain,y_train=ytrain,x_test=xtest,
            numeric_mask=numeric,candidate_values=np.array([
                list(p.values())[0] for p in candidates(method)])))
        # Test labels are deliberately absent from MATLAB input.
        quote=lambda p:str(p).replace("'","''")
        expression=f"addpath('{quote(ROOT)}'); benchmark_matlab_job('{quote(input_file)}','{quote(output_file)}','{method}');"
        subprocess.run([str(executable),'-batch',expression],check=True)
        result=loadmat(output_file,squeeze_me=True)
        key='lammda' if method=='MFGAD' else 'sigma'
        params={key:float(result['selected_parameter'])};train_auc=float(result['train_auc'])
        rows=[dict(parameters=json.dumps(p),train_auc=float(auc)) for p,auc in
              zip(candidates(method),np.atleast_1d(result['training_aucs']))]
        test_scores=valid_scores(result['test_scores'],len(ytest));fit_count=len(ytrain)
    else:
        xtrain,xtest,scaling=preprocess(xtrain,xtest)
        score_train=prepare_scorer(method,xtrain,seed+10000)
        params,train_auc,rows=select_parameters(score_train,candidates(method,score_train.n_balls) if method=='GBDO' else candidates(method),ytrain)
        # Lock training choices before constructing any held-out GBs/neighborhoods.
        (folder/'selected_parameters.json').write_text(json.dumps(params,indent=2),encoding='utf-8')
        score_test=prepare_scorer(method,xtest,seed+20000)
        if method=='GBDO':
            effective=dict(selected_k=params['k'],test_effective_k=min(params['k'],score_test.n_balls-1),
                train_n_balls=score_train.n_balls,test_n_balls=score_test.n_balls,
                training_k_range=[1,min(100,score_train.n_balls-1)],
                test_policy='clip selected k to test_n_balls-1; no label-based choice')
            (folder/'gbdo_configuration.json').write_text(json.dumps(effective,indent=2),encoding='utf-8')
        test_scores=valid_scores(score_test(params),len(ytest));fit_count=len(ytrain)
    (folder/'selected_parameters.json').write_text(json.dumps(params,indent=2),encoding='utf-8')
    (folder/'scaling.json').write_text(json.dumps(scaling,indent=2),encoding='utf-8')
    if rows:pd.DataFrame(rows).to_csv(folder/'training_grid.csv',index=False)
    np.savez_compressed(folder/'test_scores.npz',scores=test_scores,labels=ytest,
        original_indices=test_indices)
    savemat(folder/'test_scores.mat',dict(scores=test_scores,labels=ytest,
        original_indices_zero_based=test_indices,original_indices_one_based=test_indices+1))
    result=dict(fingerprint=fingerprint,method=method,dataset=dataset,seed=seed,
        parameters=params,train_auc=train_auc,test_auc=float(roc_auc_score(ytest,test_scores)),
        n_train=len(ytrain),n_fit=fit_count,n_test=len(ytest),
        runtime_seconds=time.perf_counter()-started)
    if method=='GBFES' and args.gbfes_ablation:
        write_gbfes_ablation(xtrain,ytrain,xtest,ytest,seed,params,folder)
    complete.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(f"DONE {method} {dataset} seed={seed} test_AUC={result['test_auc']:.6f}",flush=True)


def write_gbfes_ablation(xtrain,ytrain,xtest,ytest,seed,main_params,folder):
    from benchmark_shallow import load_file
    from benchmark_data import seed_all
    sys.path.insert(0,str(ROOT/'GBFES'))
    module=load_file('gbfes_ablation_core',ROOT/'GBFES/GBFES.py')
    seed_all(seed+10000);train=module.prepare_components(xtrain,L=8)
    # Alpha is selected on training scores at the fixed component-comparison sigma.
    grid=[dict(sigma=.4,alpha=round(i*.1,1)) for i in range(1,10)]
    best,_,_=select_parameters(lambda p:module.score_components(train,p['sigma'],p['alpha']),grid,ytrain)
    seed_all(seed+20000);test=module.prepare_components(xtest,L=8)
    rows=[];saved={}
    def add(section,variant,sigma,alpha,merge=True):
        score=valid_scores(module.score_components(test,sigma,alpha,merge=merge),len(ytest))
        rows.append(dict(section=section,variant=variant,sigma=sigma,alpha=alpha,
            train_auc=float(roc_auc_score(ytrain,module.score_components(train,sigma,alpha,merge=merge))),
            test_auc=float(roc_auc_score(ytest,score))))
        saved[f'{section}__{variant}']=score
    for variant,alpha in [('GRFE',1.),('GBLOF',0.),('fusion_fixed',.5),('fusion_train_alpha',best['alpha'])]:
        add('component_comparison',variant,.4,alpha)
    sigma,alpha=main_params['sigma'],main_params['alpha']
    add('module_ablation','GBFES',sigma,alpha)
    add('module_ablation','without_MGB',sigma,alpha,merge=False)
    add('module_ablation','without_sigma',None,alpha)
    pd.DataFrame(rows).to_csv(folder/'ablation_metrics.csv',index=False)
    np.savez_compressed(folder/'ablation_scores.npz',labels=ytest,**saved)


def summarize(out):
    files=list((out/'jobs').glob('*/*/complete.json'))
    if not files:return
    records=[json.loads(p.read_text(encoding='utf-8')) for p in files]
    details=pd.DataFrame([{k:r[k] for k in ['method','dataset','seed','train_auc','test_auc',
        'n_train','n_fit','n_test','runtime_seconds']}|{'parameters':json.dumps(r['parameters'],sort_keys=True)}
        for r in records])
    details.sort_values(['method','dataset','seed']).to_csv(out/'test_details.csv',index=False)
    summary=details.groupby(['method','dataset']).test_auc.agg(['mean','std','count']).reset_index()
    summary['three_splits_complete']=summary['count']==3
    summary.to_csv(out/'test_summary.csv',index=False)
    summary.pivot(index='dataset',columns='method',values='mean').to_csv(out/'auc_mean_matrix.csv')
    summary.pivot(index='dataset',columns='method',values='std').to_csv(out/'auc_std_matrix.csv')
    ablation_files=list((out/'jobs/GBFES').glob('*/ablation_metrics.csv'))
    if ablation_files:
        frames=[]
        for p in ablation_files:
            info=json.loads((p.parent/'complete.json').read_text(encoding='utf-8'))
            frame=pd.read_csv(p);frame['dataset']=info['dataset'];frame['seed']=info['seed'];frames.append(frame)
        ablation=pd.concat(frames,ignore_index=True)
        ablation.to_csv(out/'ablation_details.csv',index=False)
        ablation.groupby(['section','variant','dataset']).test_auc.agg(['mean','std','count']).to_csv(out/'ablation_summary.csv')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS)
    parser.add_argument('--datasets',nargs='+',default=DATASETS)
    parser.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'datasets')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--device',default='auto')
    parser.add_argument('--matlab-executable')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--smoke-test',action='store_true',help='One epoch for neural models; separate smoke results')
    parser.add_argument('--summarize',action='store_true')
    parser.add_argument('--gbfes-ablation',action='store_true',help='Also prepare fixed-alpha component comparisons and single-module ablations')
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    args.output=(args.output or ROOT/'benchmark_results'/('smoke' if args.smoke_test else 'stratified_v1')).resolve()
    args.data_dir=args.data_dir.resolve();args.output.mkdir(parents=True,exist_ok=True)
    if args.summarize:summarize(args.output);return
    protocol=dict(seeds=args.seeds,train_fraction=.5,stratified=True,
        parameter_selection='training labels only; first candidate on exact ties',
        shallow='independent batch scoring on train and test; fixed training-selected parameters',
        deep='normal training samples only; fixed configuration; final epoch; no test-based selection',
        preprocessing='fit training only; deep StandardScaler on normal training; other methods MinMaxScaler',
        MATLAB_preprocessing='training-derived numeric mask; nominal values unchanged; numeric test values clipped to [0,1]',
        smoke_test=args.smoke_test,mean='mean of independent test AUCs, not AUC of averaged scores',
        standard_deviation='sample SD across three splits (ddof=1)',
        missing_original_baselines=[],
        GBDO='training k=1..min(100,train_n_balls-1); test effective k=min(selected_k,test_n_balls-1); user confirmed 2026-10-14')
    if not args.worker:
        (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
        for dataset in args.datasets:
            for seed in args.seeds:
                shared_split(dataset,seed,args.data_dir,args.output)
        if args.prepare_only:
            print(f'Prepared {len(args.datasets)*len(args.seeds)} shared splits: {args.output}',flush=True);return
    failures=[]
    for method in args.methods:
        if args.worker:
            for dataset in args.datasets:
                for seed in args.seeds:
                    with threadpool_limits(limits=1):execute_job(method,dataset,seed,args)
        else:
            command=[sys.executable,str(Path(__file__).resolve()),'--worker','--methods',method,
                '--datasets',*args.datasets,'--seeds',*[str(s) for s in args.seeds],
                '--data-dir',str(args.data_dir),'--output',str(args.output),'--device',args.device]
            if args.smoke_test:command.append('--smoke-test')
            if args.gbfes_ablation:command.append('--gbfes-ablation')
            if args.matlab_executable:command+=['--matlab-executable',args.matlab_executable]
            completed=subprocess.run(command,cwd=ROOT)
            if completed.returncode:failures.append(method)
            summarize(args.output)
    if failures:
        raise RuntimeError(f'Methods failed: {failures}. Completed jobs retained for resuming.')


if __name__=='__main__':main()
