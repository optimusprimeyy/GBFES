"""Explicit MAT loading and validation of saved experimental indices."""
from pathlib import Path
import hashlib

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def validate_split(split):
    training = split['normal_train_indices']
    evaluation = split['test_indices']  # Original archive key is intentionally retained.
    if len(set(training)) != len(training) or len(set(evaluation)) != len(evaluation):
        raise ValueError('Duplicate saved sample indices')
    if set(training).intersection(evaluation):
        raise ValueError('Training and evaluation indices overlap')
    if len(split['labels']) != len(evaluation):
        raise ValueError('Evaluation labels and indices have different lengths')
    if set(split['labels']) != {0, 1}:
        raise ValueError('Expected binary labels with normal=0 and anomaly=1')
    return True

def load_mat(path, feature_key='trandata', label_key=None):
    # Keys must be specified from a dataset schema, never guessed from its scores.
    import numpy as np
    from scipy.io import loadmat
    values = loadmat(path)
    matrix = np.asarray(values[feature_key])
    if label_key is None:
        if matrix.ndim != 2 or matrix.shape[1] < 2:
            raise ValueError('Expected features plus a final binary label column')
        features, labels = matrix[:, :-1], matrix[:, -1]
    else:
        features = matrix
        labels = np.asarray(values[label_key]).reshape(-1)
    if features.ndim != 2 or len(features) != len(labels):
        raise ValueError('Invalid feature matrix or label length')
    if not np.isfinite(features).all() or set(np.unique(labels)) != {0, 1}:
        raise ValueError('Nonfinite features or undocumented label encoding')
    return features, labels
