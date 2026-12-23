"""The hand-written metrics must agree with scikit-learn and with hand calculations."""

import numpy as np
import pytest
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.metrics import all_metrics, calculate_mae, calculate_r2, calculate_rmse


def test_hand_calculation():
    actual = np.array([50.0, 60.0, 70.0])
    pred = np.array([47.0, 61.0, 70.0])
    assert calculate_mae(actual, pred) == pytest.approx((3 + 1 + 0) / 3)
    assert calculate_rmse(actual, pred) == pytest.approx(np.sqrt((9 + 1 + 0) / 3))
    assert calculate_r2(actual, pred) == pytest.approx(1 - 10 / 200)


def test_against_sklearn():
    rng = np.random.default_rng(0)
    actual = rng.uniform(0, 100, 500)
    pred = actual + rng.normal(0, 3, 500)
    assert calculate_mae(actual, pred) == pytest.approx(mean_absolute_error(actual, pred))
    assert calculate_rmse(actual, pred) == pytest.approx(np.sqrt(mean_squared_error(actual, pred)))
    assert calculate_r2(actual, pred) == pytest.approx(r2_score(actual, pred))


def test_perfect_and_bad_inputs():
    a = np.array([10.0, 20.0, 30.0])
    m = all_metrics(a, a)
    assert m["MAE_pp"] == 0 and m["RMSE_pp"] == 0 and m["R2"] == 1
    with pytest.raises(ValueError):
        calculate_mae(a, a[:2])
    with pytest.raises(ValueError):
        calculate_mae(np.array([]), np.array([]))
    with pytest.raises(ValueError):
        calculate_mae(np.array([1.0, np.nan]), np.array([1.0, 2.0]))
    assert np.isnan(calculate_r2(np.ones(3), np.ones(3)))
