"""Empirical marginal calibration, without formal conditional coverage guarantees."""
import numpy as np


def _check(samples, point):
    s, c = np.asarray(samples, dtype=float), np.asarray(point, dtype=float)
    if s.ndim != 3 or c.shape != (s.shape[0], s.shape[2]):
        raise ValueError("Expected samples[N,K,H], point[N,H]")
    if not np.isfinite(s).all() or not np.isfinite(c).all() or (c < 0).any():
        raise ValueError("Inputs must be finite; point concentrations must be nonnegative")
    return s, c


def center_samples(samples, point):
    """Add a deterministic median member for even K, then anchor the median to point.

    Input samples are physical concentrations, as in the archived experiment.
    Returns untruncated residuals; clipping happens only after tail scaling.
    """
    s, c = _check(samples, point)
    med = np.median(s, axis=1)
    if s.shape[1] % 2 == 0:
        s = np.concatenate([s, med[:, None]], axis=1)
    return s - med[:, None]


def _empirical_upper_quantile(values, probability):
    v = np.sort(np.asarray(values).ravel())
    rank = min(len(v)-1, int(np.ceil((len(v)+1)*probability))-1)
    return float(max(0, v[rank]))


def fit_tail_factors(residuals, point, truth, coverage=.9, min_halfwidth=.1):
    """Fit only on the explicitly supplied calibration segment. No split inference."""
    r, c = _check(residuals, point)
    y = np.asarray(truth, dtype=float)
    if y.shape != c.shape or not np.isfinite(y).all() or not 0 < coverage < 1 or min_halfwidth <= 0:
        raise ValueError("Invalid truth, coverage or half-width floor")
    if not np.allclose(np.median(r, axis=1), 0):
        raise ValueError("Residuals must have zero sample median")
    alpha = (1-coverage)/2
    lo, hi = np.quantile(r, [alpha, 1-alpha], axis=1)
    return (_empirical_upper_quantile((c-y)/np.maximum(-lo, min_halfwidth), 1-alpha),
            _empirical_upper_quantile((y-c)/np.maximum(hi, min_halfwidth), 1-alpha))


def apply_tail_factors(residuals, point, factors=(1., 1.)):
    r, c = _check(residuals, point)
    lower, upper = factors
    if not np.isfinite([lower, upper]).all() or min(lower, upper) < 0:
        raise ValueError("Factors must be finite and nonnegative")
    return np.maximum(c[:, None] + np.where(r < 0, lower*r, upper*r), 0)
