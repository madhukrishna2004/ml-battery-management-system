"""
Helpers shared by the training modules: validation-based grid search,
saving models with their configuration, and reproducibility information.
"""

import itertools
import json
import platform
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

from . import config
from .metrics import calculate_mae, calculate_rmse


def parameter_grid(grid):
    """Expand {"a": [1, 2], "b": [3]} into [{"a": 1, "b": 3}, {"a": 2, "b": 3}]."""
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def validation_grid_search(build_model, grid, X_train, y_train, X_val, y_val, fit_kwargs_fn=None):
    """
    Try every parameter combination: fit on TRAINING data, score on the
    VALIDATION data. The test set is never touched here.

    Parameters:
        build_model: function(params) -> unfitted estimator.
        grid: dict of parameter lists.
        fit_kwargs_fn: optional function(params) -> extra kwargs for .fit()
            (used by XGBoost for early stopping on the validation set).

    Returns:
        (best_params, results DataFrame sorted by validation RMSE, best fitted model)
    """
    rows, best = [], (np.inf, None, None)
    for params in parameter_grid(grid):
        start = time.time()
        model = build_model(params)
        kwargs = fit_kwargs_fn(params) if fit_kwargs_fn else {}
        model.fit(X_train, y_train, **kwargs)
        pred = np.clip(model.predict(X_val), 0, 100)
        rmse, mae = calculate_rmse(y_val, pred), calculate_mae(y_val, pred)
        extra = {}
        if hasattr(model, "best_iteration") and getattr(model, "best_iteration", None) is not None:
            extra["best_iteration"] = int(model.best_iteration)
        rows.append({**params, **extra, "val_RMSE_pp": round(rmse, 4), "val_MAE_pp": round(mae, 4),
                     "fit_seconds": round(time.time() - start, 1)})
        print(f"    {params} -> validation RMSE {rmse:.3f} pp, MAE {mae:.3f} pp")
        if rmse < best[0]:
            best = (rmse, {**params, **extra}, model)
    results = pd.DataFrame(rows).sort_values("val_RMSE_pp").reset_index(drop=True)
    return best[1], results, best[2]


def environment_info():
    """Library versions and timestamp, stored with every model for reproducibility."""
    return {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "random_seed": config.RANDOM_SEED,
    }


def save_model(model, name, model_config):
    """Save the fitted model (joblib) and its configuration (JSON) in models/."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = config.MODELS_DIR / f"{name}.pkl"
    joblib.dump(model, model_path, compress=3)
    config_path = config.MODELS_DIR / f"{name}_config.json"
    config_path.write_text(json.dumps({**model_config, **environment_info()}, indent=2, default=str))
    print(f"  saved {model_path.name} ({model_path.stat().st_size / 1e6:.1f} MB) and {config_path.name}")
    return model_path
