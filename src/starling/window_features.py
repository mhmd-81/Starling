"""Causal features: each row ends at the point being scored."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def window_features(x, width):
    w = sliding_window_view(np.asarray(x, dtype=float), width)
    t = np.arange(width, dtype=float); t -= t.mean()
    a, b = w[:, :-1], w[:, 1:]
    a = a - a.mean(axis=1, keepdims=True); b = b - b.mean(axis=1, keepdims=True)
    den = np.sqrt((a*a).sum(1)*(b*b).sum(1))
    corr = np.divide((a*b).sum(1), den, out=np.zeros(len(w)), where=den>0)
    return np.column_stack((w.mean(1), w.std(1), np.median(w, axis=1), w.min(1),
                            w.max(1), np.ptp(w, axis=1), w@t/(t@t),
                            np.abs(np.diff(w, axis=1)).mean(1), corr, w[:, -1]))
