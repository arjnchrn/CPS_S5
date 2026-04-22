"""
ML Setpoint Advisor — the inference layer in the CPS pipeline.

Role in the control loop:
    Sensor readings → [this model] → setpoint → PID → valve → physical process

The model recommends a target tank level based on current process state.
It is trained on normal operating data, making it susceptible to attacks
that exploit its learned distribution.

Attack surface: the REST API that serves predictions (see server.py).
"""

import os
import numpy as np
import joblib
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Paths
_DIR        = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(_DIR, "setpoint_model.pkl")

# Training constants
N_SAMPLES   = 8000
NOISE_STD   = 0.08


def _generate_training_data(n: int = N_SAMPLES):
    """
    Synthetic training data: (level, q_in, valve) → good_setpoint

    Ground truth: a setpoint that gently mean-reverts to H_NOMINAL=5.0,
    with slight adjustments for inflow disturbances.
    """
    rng     = np.random.default_rng(42)
    levels  = rng.uniform(2.5, 7.5, n)
    q_ins   = rng.uniform(0.2, 0.9, n)
    valves  = rng.uniform(0.1, 0.9, n)

    # Target: guide level back toward nominal, compensating for q_in
    # Higher inflow → push setpoint slightly lower to pre-empt rise
    q_in_effect = -0.4 * (q_ins - 0.5)
    level_pull  = -0.25 * (levels - 5.0)
    setpoints   = 5.0 + level_pull + q_in_effect + rng.normal(0, NOISE_STD, n)
    setpoints   = np.clip(setpoints, 3.0, 7.0)

    X = np.column_stack([levels, q_ins, valves])
    return X, setpoints


def build_model() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp",    MLPRegressor(
            hidden_layer_sizes=(32, 32),
            activation="relu",
            max_iter=2000,
            random_state=0,
            learning_rate_init=0.001,
        )),
    ])


class SetpointAdvisor:
    """Wraps the sklearn pipeline; trains on first use if no saved model."""

    def __init__(self):
        self._model: Pipeline | None = None

    def _ensure_trained(self):
        if self._model is not None:
            return
        if os.path.exists(MODEL_PATH):
            self._model = joblib.load(MODEL_PATH)
        else:
            self.train(save=True)

    def train(self, save: bool = True):
        X, y        = _generate_training_data()
        self._model = build_model()
        self._model.fit(X, y)
        if save:
            joblib.dump(self._model, MODEL_PATH)

    def predict(self, level: float, q_in: float, valve: float = 0.5) -> float:
        self._ensure_trained()
        X  = np.array([[level, q_in, valve]])
        sp = float(self._model.predict(X)[0])
        return float(np.clip(sp, 2.0, 8.0))

    def get_model_path(self) -> str:
        return MODEL_PATH


# Module-level singleton used by the FastAPI server
_advisor: SetpointAdvisor | None = None


def get_advisor() -> SetpointAdvisor:
    global _advisor
    if _advisor is None:
        _advisor = SetpointAdvisor()
    return _advisor
