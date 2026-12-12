"""Independent extended runner. Original strategies.py is intentionally unchanged."""
import numpy as np
from scipy.stats import ks_2samp
from starling.model_factory import make_extended_model
from starling.model_state import ModelState
from starling.model_bank import ModelBank, distance
from starling.thresholds import fit_threshold, flag
from starling.splitter import time_split
from starling.strategies import calibrate_delta

STRATEGIES = ('static', 'periodic', 'drift', 'drift_bank')


def run_extended_stream(train, test, channel, method, strategy, q=.99, fit_frac=.8,
                        window=101, lag=32, W=500, K=250, delta=None,
                        max_flag_frac=None, bank_limit=.15, bank_flag_frac=.2,
                        persistence=2, mask_size=4, forest_window=64, mlp_max_iter=100,
                        on_fit=None):
    if strategy not in STRATEGIES or K < 1 or W < 2 or persistence < 1:
        raise ValueError('invalid strategy or window configuration')
    if not 0 < fit_frac < 1 or not 0 <= bank_limit <= 1 or not 0 <= bank_flag_frac <= 1:
        raise ValueError('invalid fraction')
    if lag < 1 or mask_size < 1 or forest_window < 2 or window < 1:
        raise ValueError('invalid model window')
    train, test = np.asarray(train, float), np.asarray(test, float)
    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError('non-finite signal')
    fit_signal, _ = time_split(train, fit_frac)
    W = min(W, len(fit_signal)//2)
    if W < 2:
        raise ValueError('training signal too short')
    params = dict(q=q, window=window, lag=lag, mask_size=mask_size,
                  forest_window=forest_window, mlp_max_iter=mlp_max_iter)
    if strategy in ('drift', 'drift_bank') and delta is None:
        delta = calibrate_delta(fit_signal, W, K)
    bank = ModelBank(); events = []; refits = []; reuses = []
    n_models = 0

    def fit_state(signal, until):
        nonlocal n_models
        model = make_extended_model(method, window, lag, mask_size, forest_window, mlp_max_iter).fit(signal)
        s = model.score(signal)
        if not np.isfinite(s).any():
            raise ValueError('no valid calibration scores')
        state = ModelState(f'm{n_models:04d}', channel, method, strategy, model,
                           fit_threshold(s, q), signal[-W:].copy(), until, params.copy())
        n_models += 1
        if strategy == 'drift_bank':
            bank.add(state)
        if on_fit is not None:
            on_fit(state)
        return state

    active = fit_state(fit_signal, len(fit_signal)); threshold0 = active.threshold
    stream = np.concatenate((train, test)); offset = len(train)
    scores = np.full(len(test), np.nan); pred = np.zeros(len(test), bool)
    arrival_flags = np.zeros(len(test), bool); arrival_valid = np.zeros(len(test), bool)
    delay = getattr(active.model, 'delay', 0); streak = 0
    # Limit scoring to the needed context, not the whole growing prefix.
    context = max(window, lag, 2*lag+mask_size-1, forest_window-1)
    for start in range(0, len(test), K):
        end = min(start+K, len(test))
        if strategy != 'static' and start > 0:
            recent = stream[offset+start-W:offset+start]
            changed = strategy == 'periodic' or ks_2samp(active.reference, recent).statistic > delta
            streak = streak+1 if changed else 0
            if changed and (strategy != 'drift_bank' or streak >= persistence):
                candidate = None
                if strategy == 'drift_bank':
                    candidate = bank.select(recent, active, bank_limit, bank_flag_frac, offset+start)
                if candidate is not None:
                    active = candidate; reuses.append(start); streak = 0
                    events.append(dict(index=start, action='reuse', model_id=active.model_id))
                else:
                    lo = max(0, start-W); valid = arrival_valid[lo:start]
                    frac = arrival_flags[lo:start][valid].mean() if valid.any() else 0.
                    guard = max_flag_frac if max_flag_frac is not None else (bank_flag_frac if strategy == 'drift_bank' else None)
                    if guard is None or frac <= guard:
                        active = fit_state(recent, offset+start); refits.append(start); streak = 0
                        events.append(dict(index=start, action='refit', model_id=active.model_id))
        lo = max(0, start-context)
        segment = test[lo:end]
        if method == "linear" and len(segment) <= lag:
            block = np.full(end-start, np.nan)
        else:
            block = active.score(segment)[start-lo:]
        flags = flag(block, active.threshold)
        arrival_flags[start:end] = flags; arrival_valid[start:end] = np.isfinite(block)
        targets = np.arange(start, end)-delay
        keep = targets >= 0
        scores[targets[keep]] = block[keep]; pred[targets[keep]] = flags[keep]
    return dict(scores=scores, pred=pred, refits=refits, reuses=reuses, events=events,
                threshold=threshold0, delta=delta, delay=delay, n_models=n_models,
                final_state=active, W=W)
