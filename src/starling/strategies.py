import numpy as np
from scipy.stats import ks_2samp

from starling.data_load import load_channel
from starling.evaluation import auc_score, count_segments, event_metrics, point_metrics
from starling.models import make_model
from starling.splitter import time_split
from starling.thresholds import fit_threshold, flag

STRATEGIES = ("static", "periodic", "drift")


def calibrate_delta(fit_signal, W, K):
    """Drift limit from training data only: the largest KS distance between two
    adjacent windows inside the fit part, which we assume is stationary."""
    stats = [ks_2samp(fit_signal[s:s + W], fit_signal[s + W:s + 2 * W]).statistic
             for s in range(0, len(fit_signal) - 2 * W + 1, K)]
    return float(max(stats))


def run_stream(train, test, method, strategy, q=0.99, fit_frac=0.8, window=101, lag=32,
               W=500, K=250, delta=None, max_flag_frac=None):
    """Walk through test in blocks of K steps. Before each block, a strategy may refit
    the model and threshold on the last W points seen so far (train + earlier test).
    Nothing from the future and no labels are used."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy: {strategy}")

    fit_signal, _ = time_split(train, fit_frac)
    W = min(W, len(fit_signal) // 2)

    model = make_model(method, window, lag).fit(fit_signal)
    err_fit, _ = time_split(model.score(train), fit_frac)
    threshold0 = threshold = fit_threshold(err_fit, q)
    if strategy == "drift" and delta is None:
        delta = calibrate_delta(fit_signal, W, K)
    reference = fit_signal[-W:]            # what the current model was fitted on

    stream = np.concatenate([train, test])
    offset = len(train)
    pred = np.zeros(len(test), dtype=bool)
    scores = np.full(len(test), np.nan)
    refits = []

    for start in range(0, len(test), K):
        end = min(start + K, len(test))
        if strategy != "static" and start > 0:
            recent = stream[offset + start - W: offset + start]
            do_refit = strategy == "periodic" or ks_2samp(reference, recent).statistic > delta
            if do_refit and max_flag_frac is not None:
                if pred[max(0, start - W):start].mean() > max_flag_frac:
                    do_refit = False       # the detector calls this window abnormal: do not learn from it
            if do_refit:
                model.fit(recent)
                new_threshold = fit_threshold(model.score(recent), q)
                if not np.isnan(new_threshold):
                    threshold = new_threshold
                reference = recent
                refits.append(start)
        block = model.score(test[:end])[start:end]
        scores[start:end] = block
        pred[start:end] = flag(block, threshold)

    return {"pred": pred, "scores": scores, "refits": refits, "threshold": threshold0, "delta": delta}


def run_strategy(chan_id, method="rolling_median", strategy="static", q=0.99, fit_frac=0.8,
                 window=101, lag=32, W=500, K=250, delta=None, max_flag_frac=None, data_dir="data"):
    train, test, intervals = load_channel(chan_id, data_dir=data_dir)
    out = run_stream(train, test, method, strategy, q, fit_frac, window, lag, W, K, delta, max_flag_frac)

    valid = ~np.isnan(out["scores"])
    truth = np.zeros(len(test), dtype=bool)
    for s, e in intervals:
        truth[s:e + 1] = True

    return {
        "params": {"chan_id": chan_id, "method": method, "strategy": strategy, "window": window,
                   "lag": lag, "q": q, "fit_frac": fit_frac, "W": W, "K": K,
                   "delta": out["delta"], "max_flag_frac": max_flag_frac},
        "threshold": out["threshold"],
        "point": point_metrics(out["pred"], truth, valid),
        # scores come from different models after a refit, so one pooled AUC is not comparable: static only
        "auc": auc_score(out["scores"], truth, valid) if strategy == "static" else float("nan"),
        "events": event_metrics(out["pred"], intervals),
        "false_alarm_segments": count_segments(out["pred"] & ~truth),
        "n_refits": len(out["refits"]),
    }
