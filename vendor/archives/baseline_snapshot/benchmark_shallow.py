"""Adapters preserve supplied algorithms and use fixed training-selected parameters."""
import importlib.util
import sys
import numpy as np
from pyod.models.lof import LOF
from benchmark_data import ROOT, seed_all


def load_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def candidates(method, n_balls=None):
    if method=='GBDO':
        if n_balls is None or n_balls < 2:
            raise ValueError('GBDO requires at least two training granular balls')
        return [dict(k=k) for k in range(1,min(100,n_balls-1)+1)]
    if method=='GBFES':
        return [dict(sigma=round(s*.05,2),alpha=round(a*.1,1),L=8)
                for s in range(1,21) for a in range(1,10)]
    if method in ['LOF','GBMOD']:
        return [dict(k=k) for k in range(2,61)]
    if method=='MGBOD':
        return [dict(sigma=round(i*.05,2)) for i in range(21)]
    if method=='FGAS':
        return [dict(sigma=round(i*.05,2)) for i in range(21)]
    if method=='WFRDA':
        return [dict(sigma=round(i*.1,1)) for i in range(1,21)]
    if method=='MFGAD':
        return [dict(lammda=round(i*.1,1)) for i in range(1,21)]
    raise ValueError(method)


def prepare_scorer(method,x,seed):
    seed_all(seed)
    if method=='LOF':
        def score(params):
            model=LOF(n_neighbors=min(params['k'],len(x)-1),n_jobs=1,novelty=False).fit(x)
            return model.decision_scores_
        return score
    if method=='GBFES':
        sys.path.insert(0,str(ROOT/'GBFES'))
        module=load_file('gbfes_benchmark_core',ROOT/'GBFES/GBFES.py')
        prepared=module.prepare_components(x,L=8)
        return lambda p:module.score_components(prepared,p['sigma'],p['alpha'])
    if method=='GBMOD':
        sys.path.insert(0,str(ROOT/'GBMOD-main/Code'))
        module=load_file('gbmod_benchmark_core',ROOT/'GBMOD-main/Code/GBMOD.py')
        centers,balls,_=module.GB.getGranularBall(x)
        index=[b[:,-1].copy() for b in balls]
        def score(params):
            if len(centers)<2:
                return np.linalg.norm(x-centers[0],axis=1)
            detector=module.MS(centers.copy(),x.copy(),index,min(params['k'],len(centers)))
            return detector.GBMOD()
        return score
    if method=='GBDO':
        sys.path.insert(0,str(ROOT/'GBDO'))
        module=load_file('gbdo_benchmark_core',ROOT/'GBDO/GBDO.py')
        balls,indices,similarity=module.GB_Generate(x)
        if len(balls)<2:
            raise ValueError('GBDO requires at least two granular balls; no fallback algorithm')
        def score(params):
            return module.GBDO(balls,indices,similarity,min(params['k'],len(balls)-1))
        score.n_balls=len(balls)
        return score
    if method=='MGBOD':
        sys.path.insert(0,str(ROOT/'MGBOD-main/Code'))
        module=load_file('mgbod_benchmark_core',ROOT/'MGBOD-main/Code/MGBOD.py')
        def score(params):
            seed_all(seed)  # Same partition for every parameter candidate.
            return module.MGBOD(x,params['sigma'])
        return score
    raise ValueError(method)
