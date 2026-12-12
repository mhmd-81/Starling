"""Run-local model bank; KS plus temporal-change and residual checks."""
import numpy as np
from scipy.stats import ks_2samp


def distance(a, b):
    return max(ks_2samp(a, b).statistic,
               ks_2samp(np.diff(a), np.diff(b)).statistic)


class ModelBank:
    def __init__(self):
        self.states = []

    def add(self, state):
        self.states.append(state)

    def select(self, recent, active, limit, max_flag_frac, available_until):
        candidates = []
        for state in self.states:
            if state.model_id == active.model_id or state.trained_until > available_until:
                continue
            d = distance(state.reference, recent)
            if d > limit:
                continue
            scores = state.score(recent)
            valid = np.isfinite(scores)
            if valid.any() and (scores[valid] > state.threshold).mean() <= max_flag_frac:
                candidates.append((d, state.model_id, state))
        return min(candidates, key=lambda x: (x[0], x[1]))[2] if candidates else None
