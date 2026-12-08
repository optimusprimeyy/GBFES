"""Frozen scale-only contract; no labels, no validation/test scale fitting."""
import numpy as np
from flint import fmpq
from certified_order import exact
from variants import exact_scale, UndefinedScale


def validate_distance(distance):
    d=np.asarray(distance,dtype=float)
    if d.ndim!=2 or not len(d) or d.shape[0]!=d.shape[1]:
        raise ValueError('nonempty square distance matrix required')
    if not np.isfinite(d).all() or np.any(d<0) or not np.array_equal(d,d.T) or np.any(np.diag(d)!=0):
        raise ValueError('finite symmetric nonnegative original distance with zero diagonal required')
    return d


def fit_scale(distance):
    d=validate_distance(distance)
    # exact_scale selects positive upper-triangle D, then squares the exact
    # binary inputs and averages the two central squares when necessary.
    value=exact_scale(d)
    if not isinstance(value,fmpq) or value<=0:
        raise UndefinedScale('training positive-distance-square median must be positive and finite')
    return value


def frozen_bandwidth(kind,candidate,training_scale_q):
    candidate=exact(candidate)
    if candidate<=0:raise ValueError('positive frozen bandwidth candidate required')
    if kind=='fixed':return candidate
    if kind!='scaled':raise ValueError('unknown bandwidth version')
    if training_scale_q is None:raise UndefinedScale('training scale undefined; no validation/test fallback')
    try:scale=fmpq(training_scale_q)
    except (ValueError,TypeError,OverflowError) as error:
        raise UndefinedScale('training scale must be a finite positive exact rational') from error
    if scale<=0:raise UndefinedScale('positive finite training scale required')
    return candidate*scale


def score_engine(distance,kind,candidate,training_scale_q,engine_factory,n_samples,budget,mode='model'):
    # This entry never calls fit_scale. A singleton or all-zero TEST matrix is
    # valid with a valid frozen training bandwidth; the accepted constant-global
    # rule remains the responsibility of the unchanged OrderEngine.
    d=validate_distance(distance)
    effective=frozen_bandwidth(kind,candidate,training_scale_q)
    return engine_factory(d,effective,n_samples,budget,mode),effective
