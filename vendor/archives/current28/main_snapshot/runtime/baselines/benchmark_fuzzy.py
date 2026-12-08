"""Python ports of the supplied FGAS/WFRDA/MFGAD MATLAB implementations.

Higher scores denote anomalies. Features are already preprocessed; these
functions never normalize inputs or inspect labels. Row blocks limit temporary
memory. FGAS still needs its n-by-n transition-distance matrix.
"""
import numpy as np


def _features(data):
    x=np.asarray(data,dtype=np.float64)
    if x.ndim!=2 or min(x.shape)<1 or not np.isfinite(x).all():
        raise ValueError('Expected a nonempty finite 2-D feature matrix')
    return x


def _blocks(n,block_size):
    if not isinstance(block_size,(int,np.integer)) or block_size<1:
        raise ValueError('block_size must be a positive integer')
    for start in range(0,n,block_size):
        yield slice(start,min(start+block_size,n))


def _mask(x,numeric_mask,default):
    mask=default if numeric_mask is None else np.asarray(numeric_mask,dtype=bool)
    if mask.shape!=(x.shape[1],):
        raise ValueError('numeric_mask must contain one flag per feature')
    return mask


def FGAS(data,sigma,numeric_mask=None,block_size=256,max_iter=10000):
    """Literal FGAS formulas, including the original scalar teleport term d=.1.

    numeric_mask is accepted for a uniform adapter; the supplied FGAS relation
    applies the same formula to every already-preprocessed feature.
    """
    x=_features(data);n,m=x.shape
    if not np.isfinite(sigma) or not 0<=sigma<=1:
        raise ValueError('FGAS sigma must be in [0,1]')
    if max_iter<1:raise ValueError('max_iter must be positive')
    _mask(x,numeric_mask,np.ones(m,dtype=bool))
    distance=np.zeros((n,n),dtype=np.float64)
    for j in range(m):
        density=np.empty(n)
        for rows in _blocks(n,block_size):
            similarity=1-np.abs(x[rows,j,None]-x[None,:,j])
            similarity[similarity<sigma]=0
            density[rows]=similarity.sum(axis=1)/n
        for rows in _blocks(n,block_size):
            distance[rows]+=np.abs(density[rows,None]-density[None,:])
    degree=distance.sum(axis=1)
    if not np.any(degree):return np.zeros(n)
    if not np.isfinite(degree).all() or np.any(degree<=0):
        raise FloatingPointError('FGAS: invalid transition graph')
    # B is diagonal: B\A equals row-wise division, without a dense linear solve.
    distance/=degree[:,None]
    current=np.full(n,1/n,dtype=np.float64)
    previous=np.ones(n,dtype=np.float64)
    iteration=0
    while np.abs(previous-current).sum()>0.0001:
        if iteration>=max_iter:raise RuntimeError('FGAS: random walk did not converge')
        previous=current
        current=.1+.9*(current@distance)
        if not np.isfinite(current).all():raise FloatingPointError('FGAS: nonfinite iteration')
        iteration+=1
    span=current.max()-current.min()
    return (current-current.min())/span if span>0 else np.zeros(n)


def WFRDA(data,sigma,numeric_mask=None,block_size=256):
    """Port of WFRDA.m and wfrda_kersim.m; output is the anomaly score.

    The source's descriptive comment calls it an inlier score, but its actual
    formula is the entropy-weighted (1-density); its direction is preserved.
    """
    x=_features(data);n,m=x.shape
    if not np.isfinite(sigma) or sigma<0:raise ValueError('sigma must be nonnegative')
    numeric=_mask(x,numeric_mask,np.all(x<=1,axis=0))
    densities=np.empty((n,m))
    for j in range(m):
        radius=float(sigma) if numeric[j] else 0.
        for rows in _blocks(n,block_size):
            delta=x[None,:,j]-x[rows,j,None]
            if radius==0:
                similarity=(delta==0).astype(float)
            else:
                # Keep the original min of the two signed terms.
                similarity=np.maximum(np.minimum((delta+radius)/radius,
                                                   (-delta+radius)/radius),0.)
            densities[rows,j]=similarity.sum(axis=1)/n
    entropy=-np.log2(densities).mean(axis=0)
    total=entropy.sum()
    if total==0:return np.zeros(n)
    scores=(1-densities)@(entropy/total)
    if not np.isfinite(scores).all():raise FloatingPointError('WFRDA: nonfinite scores')
    return scores


def _mfgad_feature(x,j,radius,rows):
    distance=np.abs(x[rows,j,None]-x[None,:,j])
    # This is a hard radius cutoff, not a triangular kernel and not division
    # by radius. It also yields exact equality when radius is zero.
    distance[distance>radius]=1.
    return 1.-distance


def MFGAD(data,lammda,numeric_mask=None,block_size=256):
    """Port of MFGAD.m, mfgad_rm.m and fuzzyentropy.m.

    Attribute ties retain original column order, as in stable MATLAB sort.
    Subset similarities are built incrementally; this avoids the source's
    repeated computation of each subset without changing the subset formula.
    """
    x=_features(data);n,m=x.shape
    if m<2:raise ValueError('MFGAD source formula requires at least two features')
    if not np.isfinite(lammda) or lammda<=0:raise ValueError('lammda must be positive')
    numeric=_mask(x,numeric_mask,(x.min(axis=0)==0)&(x.max(axis=0)==1))
    if np.any(x[:,numeric]<0) or np.any(x[:,numeric]>1):
        raise ValueError('MFGAD numeric features must be in [0,1]; apply training scaler with clipping')
    radii=np.where(numeric,np.std(x,axis=0,ddof=0)/lammda,0.)
    weight=np.empty((n,m))
    for j in range(m):
        for rows in _blocks(n,block_size):
            weight[rows,j]=_mfgad_feature(x,j,radii[j],rows).sum(axis=1)/n
    # fuzzyentropy.m accumulates -(1/n)*log2(row_sum/n) sequentially.
    # Preserve that order: a different reduction can change near-tied feature
    # entropies, hence subset ordering, especially for nominal attributes.
    entropy=np.cumsum((-1.0/n)*np.log2(weight),axis=0)[-1]
    descending=np.argsort(-entropy,kind='stable')
    ascending=np.argsort(entropy,kind='stable')
    totals=[]
    for order in (descending,ascending):
        cardinality=np.empty((n,m))
        for rows in _blocks(n,block_size):
            cumulative=None
            for length,j in enumerate(order,1):
                relation=_mfgad_feature(x,j,radii[j],rows)
                if cumulative is None:cumulative=relation
                else:np.minimum(cumulative,relation,out=cumulative)
                # MATLAB k=1 keeps all m attributes; k=m keeps the first one.
                cardinality[rows,m-length]=cumulative.sum(axis=1)
        if not np.isfinite(cardinality).all() or np.any(cardinality<=0):
            raise FloatingPointError('MFGAD: invalid fuzzy cardinality')
        totals.append(((cardinality[:,1:]-cardinality[:,:-1])/cardinality[:,1:]).sum(axis=1))
    root=(totals[0]+totals[1])/(2*m-2)
    if np.any(root<0):raise FloatingPointError('MFGAD: negative square-root input')
    scores=1-weight.mean(axis=1)*np.sqrt(root)
    if not np.isfinite(scores).all():raise FloatingPointError('MFGAD: nonfinite scores')
    return scores


ALGORITHMS=dict(FGAS=FGAS,WFRDA=WFRDA,MFGAD=MFGAD)


def parameter_grid(method):
    if method=='FGAS':return [dict(sigma=round(i*.05,2)) for i in range(21)]
    if method=='WFRDA':return [dict(sigma=round(i*.1,1)) for i in range(1,21)]
    if method=='MFGAD':return [dict(lammda=round(i*.1,1)) for i in range(1,21)]
    raise ValueError(method)
