"""Model loading, SOC prediction and the coulomb-counting baseline."""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.coulomb_counting import coulomb_count
from src.prediction import ModelNotFoundError, load_model, load_model_config, predict_soc


def _features(n=5):
    return pd.DataFrame({
        "v_ocv_est": np.linspace(4.0, 3.5, n), "v_ocv_mean_60s": np.linspace(4.0, 3.5, n),
        "current": -2.0, "i_mean_60s": -2.0, "temperature": 30.0, "v_std_60s": 0.01,
        "dvdt_60s": -1e-4, "cycle_index": 10.0,
    })


def test_models_load_and_predict(models_available):
    X = _features()
    for name in ["random_forest", "xgboost"]:
        assert load_model(name) is not None
        assert load_model_config(name)["features_in_order"] == config.SOC_FEATURES
        y = predict_soc(name, X)
        assert y.shape == (5,) and ((y >= 0) & (y <= 100)).all()
        # Column order of the input does not matter - it is re-ordered internally.
        np.testing.assert_allclose(y, predict_soc(name, X[X.columns[::-1]]))


def test_prediction_input_validation(models_available):
    with pytest.raises(ValueError, match="Missing feature"):
        predict_soc("random_forest", _features().drop(columns="temperature"))
    bad = _features()
    bad.loc[0, "current"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        predict_soc("random_forest", bad)
    with pytest.raises(ValueError):
        predict_soc("random_forest", np.zeros((2, 3)))


def test_missing_model_gives_clear_error():
    with pytest.raises(ModelNotFoundError, match="run_training"):
        load_model("model_that_does_not_exist")


def test_coulomb_counting_math():
    t = np.arange(0, 3601, 60.0)                  # one hour
    soc = coulomb_count(t, np.full(t.size, -1.0), 100.0, 2.0)
    assert soc[-1] == pytest.approx(50.0)          # 1 A for 1 h from a 2 Ah cell = -50 pp
    soc = coulomb_count(t, np.full(t.size, 1.0), 10.0, 2.0)
    assert soc[-1] == pytest.approx(60.0)
    soc = coulomb_count(t, np.full(t.size, -5.0), 20.0, 2.0)
    assert soc.min() == 0.0                        # clipped at 0 %
    with pytest.raises(ValueError):
        coulomb_count(t, np.zeros(t.size), 50.0, 0.0)
