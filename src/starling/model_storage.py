"""Trusted joblib snapshots only; never load untrusted serialized objects."""
from pathlib import Path
import joblib


def save_state(state, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(state, path, compress=3)
    return path


def load_state(path):
    return joblib.load(path)


def load_mlflow_state(run_id, model_id):
    import mlflow
    path = mlflow.artifacts.download_artifacts(run_id=run_id,
                                               artifact_path=f'models/{model_id}.joblib')
    return load_state(path)
