import numpy as np


def probabilistic_metrics(samples, truth):
    """Unbiased ensemble CRPS; N windows, K members, H target times."""
    s, y = np.asarray(samples, dtype=float), np.asarray(truth, dtype=float)
    if s.ndim != 3 or y.shape != (s.shape[0], s.shape[2]) or not np.isfinite(s).all() or not np.isfinite(y).all():
        raise ValueError("Expected finite samples[N,K,H], truth[N,H]")
    if min(s.shape) < 1:
        raise ValueError("Empty ensemble")
    k = s.shape[1]
    median = np.median(s, axis=1)
    lo, hi = np.quantile(s, [.05, .95], axis=1)
    crps = np.abs(s-y[:, None]).mean()
    if k > 1:
        weights = (2*np.arange(k)-k+1)[None, :, None]
        crps -= (np.sort(s, axis=1)*weights).sum(axis=1).mean()/(k*(k-1))
    return {"MAE": float(abs(median-y).mean()),
            "RMSE": float(np.sqrt(((median-y)**2).mean())), "CRPS": float(crps),
            "coverage90": float(((y >= lo) & (y <= hi)).mean()),
            "width90": float((hi-lo).mean()),
            "interval_score90": float((hi-lo+20*np.maximum(lo-y, 0)+20*np.maximum(y-hi, 0)).mean())}
