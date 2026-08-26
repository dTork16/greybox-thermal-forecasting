"""Tests.  Run:  python -m pytest tests/ -v"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.evaluate import rolling_forecast, time_split  # noqa: E402
from src.models import MODELS, exogenous_features, make_features  # noqa: E402
from src.simulate import hvac_schedule, simulate, weather  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return simulate(n_days=30, seed=0)


# --- simulator -------------------------------------------------------------


def test_indoor_stays_in_plausible_range(data):
    assert 5.0 < data["indoor_true"].min()
    assert data["indoor_true"].max() < 40.0


def test_indoor_is_warmer_than_outdoor_on_average(data):
    """Heating is applied, so the building should be warmer than outside."""
    assert data["indoor_true"].mean() > data["outdoor"].mean()


def test_heating_runs_only_on_weekday_working_hours():
    h = hvac_schedule(14 * 24)
    t = np.arange(14 * 24)
    on = h > 0
    assert np.all((t[on] % 24 >= 7) & (t[on] % 24 < 18))
    assert np.all((t[on] // 24) % 7 < 5)
    assert on.sum() == 10 * 11  # 10 weekdays, 11 hours each


def test_solar_is_zero_at_night():
    _, solar = weather(5 * 24, seed=0)
    hour = np.arange(5 * 24) % 24
    assert np.all(solar[(hour < 6) | (hour > 18)] == 0)


def test_temp_offset_shifts_the_climate():
    warm = simulate(n_days=5, seed=1)
    cold = simulate(n_days=5, seed=1, temp_offset=-9.0)
    assert cold["outdoor"].mean() == pytest.approx(warm["outdoor"].mean() - 9.0, abs=1e-9)


def test_noise_is_applied_to_observations_only(data):
    assert not np.allclose(data["indoor"], data["indoor_true"])
    assert np.std(data["indoor"] - data["indoor_true"]) == pytest.approx(0.15, rel=0.2)


# --- evaluation protocol ---------------------------------------------------


def test_split_is_chronological_and_disjoint():
    train, test = time_split(1000, 0.6)
    assert train.max() < test.min(), "training must end before testing begins"
    assert len(np.intersect1d(train, test)) == 0


def test_exogenous_features_exclude_indoor_state(data):
    """The hybrid correction must not see indoor temperature.

    If it did, it could relearn the full dynamics and the hybrid would
    collapse onto the black box, which is exactly what happened in an
    earlier version of this code.
    """
    idx = np.arange(50, 200)
    ex = exogenous_features(data, idx)
    full = make_features(data, idx)
    for col in range(ex.shape[1]):
        assert not np.allclose(ex[:, col], full[:, 0]), "indoor state leaked in"
        assert not np.allclose(ex[:, col], full[:, 1]), "lagged indoor state leaked in"


# --- models ----------------------------------------------------------------


@pytest.mark.parametrize("key", list(MODELS))
def test_models_fit_and_predict_finite(data, key):
    train = np.arange(1, 15 * 24)
    m = MODELS[key]().fit(data, train)
    out = m.step(data["indoor"][500], data["indoor"][499], 500, data)
    assert np.isfinite(out)


def test_greybox_parameters_are_positive_and_physical(data):
    m = MODELS["grey_box"]().fit(data, np.arange(1, 30 * 24 - 1))
    c, r, g = m.params
    assert c > 0 and r > 0 and g > 0
    assert 0.1 < c < 100, "heat capacity outside plausible range"
    assert 0.1 < r < 100, "thermal resistance outside plausible range"


def test_greybox_relaxes_towards_outdoor_with_no_heating(data):
    """Sanity check on the energy balance itself."""
    m = MODELS["grey_box"]().fit(data, np.arange(1, 30 * 24 - 1))
    quiet = dict(data)
    quiet["heat"] = np.zeros_like(data["heat"])
    quiet["solar"] = np.zeros_like(data["solar"])
    quiet["outdoor"] = np.full_like(data["outdoor"], 0.0)
    state = 25.0
    for k in range(200):
        state = m.step(state, state, k, quiet)
    assert state < 5.0, "building failed to cool towards outdoor temperature"


def test_forecast_error_grows_with_lead_time(data):
    train = np.arange(1, 30 * 24 - 1)
    _, test = time_split(len(data["hour"]), 0.6)
    m = MODELS["black_box"]().fit(data, train)
    _, curve = rolling_forecast(m, data, test, 12)
    assert curve[-1] > curve[0], "error should grow when running closed-loop"
