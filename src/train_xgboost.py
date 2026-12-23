"""
Module 7 - Machine-learning model 2: XGBoost regression for SOC.

Gradient boosting builds trees SEQUENTIALLY: each new tree is fitted to the
residual errors (gradients of the loss) of the trees before it, scaled by a
learning rate. XGBoost adds L2 regularisation of the leaf weights and an
efficient histogram-based split search.

Workflow (same as Random Forest, same features, same split):
    1. Grid search over depth and learning rate. For every combination the
       number of trees is chosen by EARLY STOPPING on the VALIDATION cell
       (stop when validation RMSE has not improved for 50 rounds).
    2. Refit on training + validation cells with the selected number of trees.
    3. Save. The TEST cell is not used here.
"""

import pandas as pd
from xgboost import XGBRegressor

from . import config
from .feature_engineering import feature_matrix
from .model_utils import save_model, validation_grid_search

XGB_GRID = {
    "max_depth": [4, 6, 8],
    "learning_rate": [0.05, 0.1],
}
FIXED = {
    "n_estimators": 1500,       # upper bound; early stopping picks the real number
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "tree_method": "hist",
}


def build_xgb(params, n_estimators=None, early_stopping=True):
    """Create an unfitted XGBoost regressor with a fixed seed."""
    settings = {**FIXED, **params}
    if n_estimators is not None:
        settings["n_estimators"] = n_estimators
    return XGBRegressor(random_state=config.RANDOM_SEED, n_jobs=-1, objective="reg:squarederror",
                        eval_metric="rmse",
                        early_stopping_rounds=50 if early_stopping else None, **settings)


def train_xgboost(train_df, val_df, data_source):
    """
    Tune, refit and save the XGBoost SOC model.

    Returns:
        (fitted model, tuning results DataFrame, best params)
    """
    print("\n[XGBoost] hyper-parameter search with early stopping on the validation cell")
    X_train = feature_matrix(train_df)
    y_train = train_df[config.SOC_TARGET].to_numpy()
    X_val = feature_matrix(val_df)
    y_val = val_df[config.SOC_TARGET].to_numpy()

    best_params, results, _ = validation_grid_search(
        build_xgb, XGB_GRID, X_train, y_train, X_val, y_val,
        fit_kwargs_fn=lambda p: {"eval_set": [(X_val, y_val)], "verbose": False},
    )
    n_trees = best_params.pop("best_iteration") + 1
    print(f"  best parameters: {best_params}, trees: {n_trees}")

    final_df = pd.concat([train_df, val_df], ignore_index=True)
    model = build_xgb(best_params, n_estimators=n_trees, early_stopping=False)
    model.fit(feature_matrix(final_df), final_df[config.SOC_TARGET].to_numpy(), verbose=False)

    importances = dict(zip(config.SOC_FEATURES, [round(float(x), 4) for x in model.feature_importances_]))
    save_model(model, "xgboost_model", {
        "model": "XGBRegressor",
        "target": config.SOC_TARGET,
        "features_in_order": config.SOC_FEATURES,
        "best_params": {**best_params, "n_estimators": n_trees},
        "fixed_params": {k: v for k, v in FIXED.items() if k != "n_estimators"},
        "search_grid": XGB_GRID,
        "final_fit_rows": len(final_df),
        "final_fit_cells": sorted(final_df["cell_id"].unique()),
        "data_source": data_source,
        "feature_importances": importances,
    })
    return model, results, {**best_params, "n_estimators": n_trees}
