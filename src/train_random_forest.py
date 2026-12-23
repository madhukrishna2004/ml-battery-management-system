"""
Module 6 - Machine-learning model 1: Random Forest regression for SOC.

Random Forest = many decision trees, each trained on a bootstrap sample of
the rows and a random subset of features at every split. The prediction is
the AVERAGE of the trees, which reduces the variance (over-fitting) of a
single deep tree.

Workflow:
    1. Hyper-parameter search: fit on (a fixed random subset of) the TRAINING
       cells, score on the VALIDATION cell.
    2. Refit the best configuration on training + validation cells.
    3. Save the model and its configuration. The TEST cell is not used here.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from . import config
from .feature_engineering import feature_matrix
from .model_utils import save_model, validation_grid_search

# Small, explainable grid. Deeper trees fit more detail; larger leaves smooth.
RF_GRID = {
    "n_estimators": [120],
    "max_depth": [10, 16, 22],
    "min_samples_leaf": [10, 30],
    "max_features": [0.6],
}
TUNING_SUBSAMPLE = 0.3  # fraction of training rows used during the grid search (speed)


def build_rf(params):
    """Create an unfitted Random Forest with a fixed seed for reproducibility."""
    return RandomForestRegressor(random_state=config.RANDOM_SEED, n_jobs=-1, **params)


def train_random_forest(train_df, val_df, data_source):
    """
    Tune, refit and save the Random Forest SOC model.

    Returns:
        (fitted model, tuning results DataFrame, best params)
    """
    print("\n[Random Forest] hyper-parameter search on the validation cell")
    rng = np.random.default_rng(config.RANDOM_SEED)
    tune_rows = rng.random(len(train_df)) < TUNING_SUBSAMPLE
    X_tune = feature_matrix(train_df[tune_rows])
    y_tune = train_df.loc[tune_rows, config.SOC_TARGET].to_numpy()
    X_val = feature_matrix(val_df)
    y_val = val_df[config.SOC_TARGET].to_numpy()

    best_params, results, _ = validation_grid_search(build_rf, RF_GRID, X_tune, y_tune, X_val, y_val)
    print(f"  best parameters: {best_params}")

    # Final fit on all training + validation rows (the test cell stays unseen).
    final_df = pd.concat([train_df, val_df], ignore_index=True)
    model = build_rf(best_params)
    model.fit(feature_matrix(final_df), final_df[config.SOC_TARGET].to_numpy())

    importances = dict(zip(config.SOC_FEATURES, np.round(model.feature_importances_, 4).tolist()))
    save_model(model, "random_forest_model", {
        "model": "RandomForestRegressor",
        "target": config.SOC_TARGET,
        "features_in_order": config.SOC_FEATURES,
        "best_params": best_params,
        "search_grid": RF_GRID,
        "tuning_subsample_fraction": TUNING_SUBSAMPLE,
        "final_fit_rows": len(final_df),
        "final_fit_cells": sorted(final_df["cell_id"].unique()),
        "data_source": data_source,
        "feature_importances": importances,
    })
    return model, results, best_params
