"""One MLflow run per channel/method/strategy; every fitted state is an artifact."""
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import mlflow
from starling.model_storage import save_state
from starling.model_registry import register_state
from starling.adaptive_strategy import run_extended_stream
from starling.strategy_evaluation import evaluate_stream


def tracked_strategy(train, test, intervals, channel, method, strategy, batch_id,
                     tracking_uri='sqlite:///mlflow.db', experiment='starling-strategies',
                     registry='initial_final', **kwargs):
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=f'{channel}-{method}-{strategy}'):
        mlflow.set_tag('batch_id', batch_id)
        mlflow.log_params(dict(chan_id=channel, method=method, strategy=strategy, **kwargs))
        with TemporaryDirectory() as tmp:
            paths = {}; initial = None
            def on_fit(state):
                nonlocal initial
                path = save_state(state, Path(tmp)/f'{state.model_id}.joblib')
                paths[state.model_id] = path
                mlflow.log_artifact(str(path), artifact_path='models')
                if initial is None:
                    initial = state
                if registry == 'all':
                    register_state(state, path)
            out = run_extended_stream(train, test, channel, method, strategy, on_fit=on_fit, **kwargs)
            if registry == 'initial_final':
                register_state(initial, paths[initial.model_id])
                final = out['final_state']
                if final.model_id != initial.model_id:
                    register_state(final, paths[final.model_id])
            result = evaluate_stream(out, intervals)
            metrics = dict(**result['point'], auc=result['auc'] if strategy=='static' else float('nan'),
                           coverage=result['coverage'], threshold=out['threshold'],
                           n_refits=len(out['refits']), n_reuses=len(out['reuses']),
                           n_models=out['n_models'], delay=out['delay'],
                           false_alarm_segments=result['false_alarm_segments'],
                           events_detected=sum(e['detected'] for e in result['events']))
            if out['delta'] is not None:
                metrics['effective_delta'] = out['delta']
            mlflow.log_metrics({k:float(v) for k,v in metrics.items() if math.isfinite(v)})
            mlflow.log_dict({'transitions':out['events'], 'events':result['events'],
                             'effective_W':out['W'], 'final_model_id':out['final_state'].model_id}, 'timeline.json')
            return metrics
