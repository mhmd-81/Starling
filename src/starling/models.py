import numpy as np
from sklearn.linear_model import LinearRegression

from starling.detectors import trailing_deviation


def make_windows(x,lag):
    x=np.asanyarray(x,dtype=float)
    if len(x) <= lag:
        raise ValueError(f'length {len(x)} is too short for {lag}')
    idx = np.arange(lag)[None, :] + np.arange(len(x) - lag)[:, None]
    return x[idx], x[lag:]


class LinearForecaster():
    def __init__(self,lag=32):
        self.lag = lag
        self.model = LinearRegression()

    def fit(self,x):
        X, y = make_windows(x, self.lag)
        self.model.fit(X,y)
        return self
    def score(self,x):
        X, y = make_windows(x, self.lag)
        err = np.abs(y - self.model.predict(X))
        return np.concatenate([np.full(self.lag, np.nan), err])


class RollingMedianModel():
    """Same fit/score interface as LinearForecaster. Nothing is learned, so fit does nothing."""
    def __init__(self, window=101):
        self.window = window

    def fit(self, x):
        return self

    def score(self, x):
        return trailing_deviation(x, self.window)


def make_model(method, window=101, lag=32):
    if method == "rolling_median":
        return RollingMedianModel(window)
    if method == "linear":
        return LinearForecaster(lag)
    raise ValueError(f"unknown method: {method}")