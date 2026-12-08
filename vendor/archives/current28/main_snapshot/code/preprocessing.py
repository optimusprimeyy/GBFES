"""Exactly the archived scaler operations, with the NEW permitted fit scopes."""
import numpy as np
from sklearn.preprocessing import MinMaxScaler,StandardScaler
from run_common import array_sha


def stats(scaler,scope,indices,columns,kind,clip):
    result=dict(kind=kind,fit_scope=scope,fit_samples=len(indices),fit_indices_sha256=array_sha(indices),
        columns=np.asarray(columns).tolist(),clip=clip)
    if scaler is not None:
        for name in ('mean_','var_','scale_','min_','data_min_','data_max_','data_range_','n_samples_seen_'):
            if hasattr(scaler,name):result[name]=np.asarray(getattr(scaler,name)).tolist()
    return result


def shallow_features(raw_test,test_indices,fuzzy=False):
    columns=((raw_test<=1).all(axis=0)&(raw_test.min(axis=0)>=0)) if fuzzy else np.ones(raw_test.shape[1],dtype=bool)
    values=raw_test.copy();scaler=None
    if columns.any():
        scaler=MinMaxScaler(clip=fuzzy).fit(raw_test[:,columns])
        values[:,columns]=scaler.transform(raw_test[:,columns])
    metadata=stats(scaler,'complete_test_batch',test_indices,np.flatnonzero(columns),'minmax',fuzzy)
    metadata.update(normal_training_used=False,feature_sha256=array_sha(values),
        numeric_column_mask=columns.tolist() if fuzzy else None,
        numeric_mask_rule='full-test[0,1] range heuristic retained from archived adapter; not semantic type metadata' if fuzzy else None)
    return values,columns,metadata


def deep_features(normal_train,raw_test,train_indices):
    # Match the archived preprocess() boolean-column indexing and scatter,
    # including array layout and its floating-point reduction order.
    columns=np.ones(normal_train.shape[1],dtype=bool)
    train,test=normal_train.copy(),raw_test.copy()
    scaler=StandardScaler().fit(normal_train[:,columns])
    train[:,columns]=scaler.transform(normal_train[:,columns])
    test[:,columns]=scaler.transform(raw_test[:,columns])
    metadata=stats(scaler,'normal_training_only',train_indices,np.flatnonzero(columns),'standard',False)
    metadata.update(normal_training_used=True,test_features_used_for_fit=False,
        transformed_train_sha256=array_sha(train),transformed_test_sha256=array_sha(test))
    return train,test,metadata
