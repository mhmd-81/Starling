from starling.models import make_model
from starling.masked_mlp import MaskedMLP
from starling.isolation_forest import WindowIsolationForest

METHODS = ('rolling_median', 'linear', 'masked_mlp', 'isolation_forest')


def make_extended_model(method, window=101, lag=32, mask_size=4, forest_window=64, mlp_max_iter=100):
    if method == 'masked_mlp':
        return MaskedMLP(lag, mask_size, mlp_max_iter)
    if method == 'isolation_forest':
        return WindowIsolationForest(forest_window)
    return make_model(method, window, lag)
