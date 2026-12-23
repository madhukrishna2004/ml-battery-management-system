"""
Prediction helpers: load saved models and estimate SOC / SOH.

Used by the evaluation script, the dashboard and the simulation lab, so all
three use exactly the same models, feature order and output clipping.
"""

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from . import config

SOC_MODEL_FILES = {
    "random_forest": "random_forest_model.pkl",
    "xgboost": "xgboost_model.pkl",
}


class ModelNotFoundError(FileNotFoundError):
    """Raised with a helpful message when a trained model file is missing."""


def model_path(name):
    filename = SOC_MODEL_FILES.get(name, f"{name}.pkl")
    return config.MODELS_DIR / filename


@lru_cache(maxsize=8)
def load_model(name):
    """
    Load a trained model by name ("random_forest", "xgboost" or "soh_model").
    Cached so the dashboard does not reload it on every refresh.
    """
    path = model_path(name)
    if not path.exists():
        raise ModelNotFoundError(
            f"Trained model '{path.name}' not found in models/. "
            f"Run 'python scripts/run_training.py' first."
        )
    return joblib.load(path)


def load_model_config(name):
    """Return the JSON configuration saved next to a model (empty dict if absent)."""
    stem = model_path(name).stem
    path = config.MODELS_DIR / f"{stem}_config.json"
    return json.loads(path.read_text()) if path.exists() else {}


def available_soc_models():
    """Names of the SOC models whose files exist."""
    return [name for name in SOC_MODEL_FILES if model_path(name).exists()]


def predict_soc(model_name, features):
    """
    Estimate SOC (%) with a saved model.

    Parameters:
        model_name: "random_forest" or "xgboost".
        features: DataFrame containing the columns of config.SOC_FEATURES
            (any order - they are re-ordered here), or a 2-D array already in
            the training order.

    Returns:
        numpy array of SOC estimates clipped to the physical range [0, 100] %.
    """
    model = load_model(model_name)
    if isinstance(features, pd.DataFrame):
        missing = [c for c in config.SOC_FEATURES if c not in features.columns]
        if missing:
            raise ValueError(f"Missing feature columns for SOC prediction: {missing}")
        X = features[config.SOC_FEATURES].to_numpy(dtype=float)
    else:
        X = np.atleast_2d(np.asarray(features, dtype=float))
        if X.shape[1] != len(config.SOC_FEATURES):
            raise ValueError(f"Expected {len(config.SOC_FEATURES)} features in the order "
                             f"{config.SOC_FEATURES}, got {X.shape[1]}")
    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains NaN or infinite values.")
    return np.clip(model.predict(X), 0.0, 100.0)


def predict_soh(features_df):
    """Estimate SOH (%) from the health-indicator features (config.SOH_FEATURES)."""
    model = load_model("soh_model")
    return model.predict(features_df[config.SOH_FEATURES].to_numpy(dtype=float))
