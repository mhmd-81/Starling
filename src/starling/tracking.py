import mlflow


def log_run(result, experiment="starling-baselines", tracking_uri="sqlite:///mlflow.db",
            tags=None, run_name=None):
    """Record one run_channel() / run_strategy() result: its parameters and its metrics."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)

    p = result["params"]
    events = result["events"]
    metrics = {
        "threshold": result["threshold"],
        "auc": result["auc"],
        **result["point"],
        "false_alarm_segments": result["false_alarm_segments"],
        "events_detected": sum(e["detected"] for e in events),
        "n_events": len(events),
        "mean_event_coverage": sum(e["flagged_fraction"] for e in events) / len(events),
        "n_refits": result.get("n_refits", 0),
    }
    name = run_name or f"{p.get('strategy', 'static')}-{p['method']}-{p['chan_id']}-q{p['q']}"
    with mlflow.start_run(run_name=name):
        if tags:
            mlflow.set_tags(tags)
        mlflow.log_params(p)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()
                            if v is not None and v == v})   # skip None and NaN
