"""
Evaluation metrics, written out explicitly so they can be explained in a viva.

All SOC metrics are in SOC PERCENTAGE POINTS (pp) because SOC is expressed in %.
Example: reference 50 %, estimate 47 % -> error of 3 pp (not 6 %).
"""

import numpy as np


def _as_arrays(actual_values, predicted_values):
    actual = np.asarray(actual_values, dtype=float)
    predicted = np.asarray(predicted_values, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError(f"Shape mismatch: {actual.shape} vs {predicted.shape}")
    if actual.size == 0:
        raise ValueError("Cannot compute a metric on empty arrays.")
    if np.isnan(actual).any() or np.isnan(predicted).any():
        raise ValueError("Inputs contain NaN values.")
    return actual, predicted


def calculate_mae(actual_values, predicted_values):
    """
    Mean Absolute Error between reference SOC and estimated SOC.

        MAE = (1/n) * sum |y_i - y_hat_i|

    Parameters:
        actual_values: reference SOC values (%).
        predicted_values: estimated SOC values (%).

    Returns:
        MAE in SOC percentage points.
    """
    actual, predicted = _as_arrays(actual_values, predicted_values)
    # Average of the absolute differences: every error counts linearly.
    return float(np.mean(np.abs(actual - predicted)))


def calculate_rmse(actual_values, predicted_values):
    """
    Root Mean Square Error.

        RMSE = sqrt( (1/n) * sum (y_i - y_hat_i)^2 )

    Squaring penalises large errors more than MAE does, so RMSE >= MAE;
    a big gap between them means a few large errors.

    Returns:
        RMSE in SOC percentage points.
    """
    actual, predicted = _as_arrays(actual_values, predicted_values)
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def calculate_r2(actual_values, predicted_values):
    """
    Coefficient of determination.

        R^2 = 1 - SS_res / SS_tot
        SS_res = sum (y_i - y_hat_i)^2      (error left by the model)
        SS_tot = sum (y_i - mean(y))^2      (error of always predicting the mean)

    R^2 = 1 is perfect, 0 means no better than the mean, negative is worse.

    Returns:
        R^2 (dimensionless).
    """
    actual, predicted = _as_arrays(actual_values, predicted_values)
    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - actual.mean()) ** 2)
    if ss_tot == 0:
        return float("nan")  # undefined when the reference is constant
    return float(1.0 - ss_res / ss_tot)


def all_metrics(actual_values, predicted_values):
    """Return MAE, RMSE (pp) and R^2 together, plus the maximum absolute error."""
    actual, predicted = _as_arrays(actual_values, predicted_values)
    return {
        "MAE_pp": calculate_mae(actual, predicted),
        "RMSE_pp": calculate_rmse(actual, predicted),
        "R2": calculate_r2(actual, predicted),
        "MaxAE_pp": float(np.max(np.abs(actual - predicted))),
        "n_samples": int(actual.size),
    }
