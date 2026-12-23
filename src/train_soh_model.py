"""
Module 8 - Optional SOH estimation (implemented only when the dataset
provides MEASURED discharge capacity).

Target : SOH_measured = 100 * measured discharge capacity / rated capacity.
Inputs : health indicators observable early in a cycle (see
         feature_engineering.build_soh_table) - never the capacity itself.
Model  : Random Forest regression, tuned on the validation cell, evaluated on
         the held-out test cell (same cell split as the SOC models).

If the dataset has no capacity labels, check_soh_support() returns False and
the dashboard shows "SOH estimation is not available for the selected dataset."
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from . import config
from .model_utils import save_model, validation_grid_search

SOH_GRID = {"n_estimators": [300], "max_depth": [4, 8, None], "min_samples_leaf": [1, 3]}
SOH_NOT_AVAILABLE_MESSAGE = "SOH estimation is not available for the selected dataset."


def check_soh_support(soh_table, min_cycles_per_split=10):
    """SOH is supported only if every split has enough labelled cycles."""
    if soh_table is None or soh_table.empty:
        return False
    return bool(soh_table.groupby("split").size().min() >= min_cycles_per_split
                and soh_table["split"].nunique() == 3)


def train_soh_model(soh_table, data_source):
    """
    Tune on train/validation cells, refit on both, save, and return
    (model, tuning results, test predictions DataFrame).
    """
    table = soh_table.dropna(subset=config.SOH_FEATURES + [config.SOH_TARGET])
    train = table[table["split"] == "train"]
    val = table[table["split"] == "validation"]
    test = table[table["split"] == "test"].copy()

    def build(params):
        return RandomForestRegressor(random_state=config.RANDOM_SEED, n_jobs=-1, **params)

    print("\n[SOH Random Forest] hyper-parameter search on the validation cell")
    best_params, results, _ = validation_grid_search(
        build, SOH_GRID,
        train[config.SOH_FEATURES].to_numpy(), train[config.SOH_TARGET].to_numpy(),
        val[config.SOH_FEATURES].to_numpy(), val[config.SOH_TARGET].to_numpy(),
    )
    final = pd.concat([train, val])
    model = build(best_params)
    model.fit(final[config.SOH_FEATURES].to_numpy(), final[config.SOH_TARGET].to_numpy())

    # Held-out test predictions (evaluation happens in model_evaluation.py).
    test["soh_predicted"] = model.predict(test[config.SOH_FEATURES].to_numpy())
    save_model(model, "soh_model", {
        "model": "RandomForestRegressor (SOH)",
        "target": config.SOH_TARGET,
        "features_in_order": config.SOH_FEATURES,
        "best_params": best_params,
        "search_grid": SOH_GRID,
        "rated_capacity_ah": config.RATED_CAPACITY_AH,
        "train_cells": sorted(train["cell_id"].unique()),
        "validation_cells": sorted(val["cell_id"].unique()),
        "test_cells": sorted(test["cell_id"].unique()),
        "dropped_rows_missing_features": int(len(soh_table) - len(table)),
        "data_source": data_source,
        "feature_importances": dict(zip(config.SOH_FEATURES,
                                        np.round(model.feature_importances_, 4).tolist())),
    })
    return model, results, test
