import numpy as np
from sklearn.ensemble import IsolationForest
from starling.window_features import window_features


class WindowIsolationForest:
    def __init__(self, width=64):
        self.width = width
        self.model = IsolationForest(n_estimators=100, max_samples=256, random_state=42, n_jobs=1)

    def fit(self, x):
        self.model.fit(window_features(x, self.width))
        return self

    def score(self, x):
        out = np.full(len(x), np.nan)
        if len(x) >= self.width:
            out[self.width-1:] = -self.model.score_samples(window_features(x, self.width))
        return out
