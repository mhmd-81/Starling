from dataclasses import dataclass
import numpy as np


@dataclass
class ModelState:
    model_id: str
    channel: str
    method: str
    strategy: str
    model: object
    threshold: float
    reference: np.ndarray
    trained_until: int  # exclusive index in concatenated train/test stream
    params: dict

    def score(self, x):
        return self.model.score(x)
