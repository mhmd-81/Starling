"""Masked multi-output reconstruction with explicit availability delay."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


class MaskedMLP:
    def __init__(self, lag=32, mask_size=4, max_iter=100):
        self.lag, self.mask_size = lag, mask_size
        self.width = 2 * lag + mask_size
        self.delay = lag + mask_size - 1
        self.scaler = StandardScaler()
        self.model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=max_iter,
                                  random_state=42, early_stopping=False)

    def _windows(self, x):
        w = sliding_window_view(np.asarray(x, dtype=float), self.width)
        return np.concatenate((w[:, :self.lag], w[:, -self.lag:]), axis=1), w[:, self.lag:-self.lag]

    def fit(self, x):
        x = np.asarray(x, dtype=float)
        self.scaler.fit(x.reshape(-1, 1))
        z = self.scaler.transform(x.reshape(-1, 1)).ravel()
        X, y = self._windows(z)
        self.model.fit(X, y)
        return self

    def score(self, x):
        # Score the first masked point only, at the time its full context arrives.
        x = np.asarray(x, dtype=float)
        out = np.full(len(x), np.nan)
        if len(x) >= self.width:
            z = self.scaler.transform(x.reshape(-1, 1)).ravel()
            X, y = self._windows(z)
            pred = self.model.predict(X).reshape(len(X), self.mask_size)
            out[self.width-1:] = np.abs(y[:, 0] - pred[:, 0]) * self.scaler.scale_[0]
        return out
