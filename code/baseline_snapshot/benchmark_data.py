"""Shared splits and training-only preprocessing for the revision benchmark."""
import hashlib
import json
import random
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

ROOT = Path(__file__).resolve().parent
DATASETS = [
    'bands_band_6_variant1','bands_band_16_variant1','bands_band_42_variant1',
    'breast_cancer_variant1','cardio','cardiotocography_2and3_33_variant1',
    'chess_nowin_16_variant1','ecoli','glass','letter','mushroom_p_85_variant1',
    'mushroom_p_365_variant1','mushroom_p_467_variant1','mushroom_p_573_variant1',
    'pendigits','satellite','satimage2','sick_sick_35_variant1',
    'tic_tac_toe_negative_12_variant1','tic_tac_toe_negative_26_variant1',
    'tic_tac_toe_negative_32_variant1','tic_tac_toe_negative_54_variant1',
    'tic_tac_toe_negative_69_variant1','vowels','waveform_0_100_variant1',
    'wine','wpbc_variant1','zoo_variant1']
SEEDS = [42,43,44]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)


def load_raw(dataset, data_dir):
    source = Path(data_dir)/f'{dataset}.mat'
    data = loadmat(source)
    if 'trandata' in data:
        matrix = np.asarray(data['trandata'],dtype=float)
        x,y=matrix[:,:-1],matrix[:,-1]
    elif 'X' in data and 'y' in data:
        x,y=np.asarray(data['X'],dtype=float),np.asarray(data['y']).reshape(-1)
    else:
        raise ValueError(f'{source}: expected trandata or X/y')
    if x.ndim!=2 or len(x)!=len(y) or not np.isfinite(x).all():
        raise ValueError(f'{source}: invalid feature matrix')
    if not np.array_equal(np.unique(y),[0,1]):
        raise ValueError(f'{source}: expected labels 0=normal, 1=anomaly')
    return x,y.astype(int),hashlib.sha256(source.read_bytes()).hexdigest()


def shared_split(dataset,seed,data_dir,out):
    x,y,digest=load_raw(dataset,data_dir)
    train,test=train_test_split(np.arange(len(y)),test_size=.5,stratify=y,random_state=seed)
    path=Path(out)/'splits'/f'{dataset}__{seed}.npz'
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        with np.load(path) as stored:
            if str(stored['source_sha256'])!=digest:
                raise ValueError(f'Dataset changed since split preparation: {dataset}')
            assert np.array_equal(stored['train_indices'],train)
            assert np.array_equal(stored['test_indices'],test)
    else:
        np.savez_compressed(path,train_indices=train,test_indices=test,source_sha256=digest)
    assert not np.intersect1d(train,test).size
    assert np.array_equal(np.sort(np.r_[train,test]),np.arange(len(y)))
    assert abs(len(train)-len(test))<=1
    return x[train],y[train],x[test],y[test],train,test,digest


def preprocess(train,test,kind='minmax',fit_mask=None,numeric_mask=None,clip=False):
    fit=train if fit_mask is None else train[fit_mask]
    if len(fit)==0:
        raise ValueError('No training samples for preprocessing')
    columns=np.ones(train.shape[1],dtype=bool) if numeric_mask is None else numeric_mask
    a,b=train.copy(),test.copy()
    metadata=dict(kind=kind,fit_samples=len(fit),columns=np.flatnonzero(columns).tolist(),clip=clip)
    if columns.any():
        scaler=(StandardScaler() if kind=='standard' else MinMaxScaler(clip=clip)).fit(fit[:,columns])
        a[:,columns]=scaler.transform(train[:,columns])
        b[:,columns]=scaler.transform(test[:,columns])
        metadata.update(fit_min=fit[:,columns].min(axis=0).tolist(),
                        fit_max=fit[:,columns].max(axis=0).tolist())
    return a,b,metadata
