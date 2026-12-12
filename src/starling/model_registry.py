"""Register selected snapshots as MLflow pyfunc models (MLflow 3.x)."""
import mlflow
import numpy as np
import pandas as pd
from starling.model_storage import load_state


class StatePyfunc(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.state = load_state(context.artifacts['state'])

    def predict(self, context, model_input, params=None):
        x = np.asarray(model_input, dtype=float).reshape(-1)
        scores = self.state.score(x)
        return pd.DataFrame({'score': scores, 'anomaly': scores > self.state.threshold})


def register_state(state, path):
    name = f'starling-{state.channel}-{state.method}-{state.strategy}'
    info = mlflow.pyfunc.log_model(name=f'registry-{state.model_id}', python_model=StatePyfunc(),
                                  artifacts={'state': str(path)}, registered_model_name=name,
                                  code_paths=[str(__import__('pathlib').Path(__file__).parent)],
                                  pip_requirements=['mlflow=='+mlflow.__version__,
                                      'numpy=='+np.__version__, 'pandas=='+pd.__version__,
                                      'scikit-learn=='+__import__('sklearn').__version__,
                                      'scipy=='+__import__('scipy').__version__,
                                      'joblib=='+__import__('joblib').__version__])
    version = getattr(info, 'registered_model_version', None)
    if version is not None:
        client = mlflow.MlflowClient()
        for k, v in {'model_id': state.model_id, 'trained_until': state.trained_until,
                     'threshold': state.threshold}.items():
            client.set_model_version_tag(name, str(version), k, str(v))
    return info
