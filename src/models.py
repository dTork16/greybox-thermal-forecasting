"""
Three models for forecasting indoor temperature.

All three are given identical inputs and identical training data. They
differ only in how much structure is imposed.

  black_box  Ridge regression on lagged features. No physics. Excellent at
             one step ahead because indoor temperature is highly
             autocorrelated, so the previous reading is almost the answer.

  grey_box   A one-capacitance (1R1C) thermal model whose three physical
             parameters are estimated from data by least squares. The
             structure is fixed by an energy balance; only the parameters
             are learned.

  hybrid     The 1R1C model plus a Ridge correction trained on its
             residuals. The correction sees only the *exogenous* drivers
             (weather, solar, heating, time of day) and never the indoor
             state. That restriction is deliberate: given the indoor state
             the correction could simply relearn the whole map, and the
             hybrid would collapse onto the black box. An earlier version
             of this code made exactly that mistake and the two models
             agreed to three decimal places.

The interesting comparison is not one-step accuracy but multi-step
forecasting, where the model must run on its own predictions. A model with
no structure drifts; a model with an energy balance cannot drift far,
because the balance pins it to the driving conditions.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from sklearn.linear_model import Ridge


# ---------------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------------


def exogenous_features(data: dict, idx: np.ndarray) -> np.ndarray:
    """Drivers only. No indoor state, so this cannot reproduce the dynamics."""
    check_index(data, idx)
    hour = idx % 24
    return np.column_stack([
        data["outdoor"][idx],
        data["solar"][idx],
        data["heat"][idx],
        np.sin(2 * np.pi * hour / 24),
        np.cos(2 * np.pi * hour / 24),
    ])


def check_index(data: dict, idx: np.ndarray) -> None:
    """Guard the one-step lag and the one-step-ahead target."""
    n = len(data["indoor"])
    if idx.min() < 1:
        raise ValueError("index must start at 1 or later: features use a lag")
    if idx.max() + 1 >= n:
        raise ValueError(
            f"index runs to {idx.max()}, but the target at {idx.max() + 1} "
            f"is past the end of the series (length {n})"
        )


def make_features(data: dict, idx: np.ndarray) -> np.ndarray:
    """Features available at time k for predicting time k+1."""
    check_index(data, idx)
    return np.column_stack([
        data["indoor"][idx],
        data["indoor"][idx - 1],
        data["outdoor"][idx],
        data["solar"][idx],
        data["heat"][idx],
        data["indoor"][idx] - data["outdoor"][idx],
    ])


# ---------------------------------------------------------------------------
# Black box
# ---------------------------------------------------------------------------


class BlackBox:
    """Ridge regression predicting the next indoor temperature."""

    name = "Black box (Ridge on lags)"

    def __init__(self, alpha: float = 1.0):
        self.model = Ridge(alpha=alpha)

    def fit(self, data: dict, idx: np.ndarray) -> "BlackBox":
        self.model.fit(make_features(data, idx), data["indoor"][idx + 1])
        return self

    def step(self, state: float, prev: float, k: int, data: dict) -> float:
        f = np.array([[state, prev, data["outdoor"][k], data["solar"][k],
                       data["heat"][k], state - data["outdoor"][k]]])
        return float(self.model.predict(f)[0])


# ---------------------------------------------------------------------------
# Grey box
# ---------------------------------------------------------------------------


class GreyBox:
    """1R1C energy balance with parameters estimated from data.

        C dT/dt = (T_out - T) / R + g * solar + heat

    Estimated parameters: C [kWh/K], R [K/kW], g [kW per unit irradiance].
    The structure is not learned; only these three numbers are.
    """

    name = "Grey box (1R1C energy balance)"

    def __init__(self):
        self.params = None

    @staticmethod
    def _rate(temp, k, data, c, r, g):
        return ((data["outdoor"][k] - temp) / r + g * data["solar"][k]
                + data["heat"][k]) / c

    def fit(self, data: dict, idx: np.ndarray) -> "GreyBox":
        check_index(data, idx)
        target = data["indoor"][idx + 1]

        def residual(theta):
            c, r, g = np.exp(theta)  # log-parameterised to keep them positive
            pred = data["indoor"][idx] + self._rate(
                data["indoor"][idx], idx, data, c, r, g
            )
            return pred - target

        out = least_squares(residual, np.log([1.0, 4.0, 2.0]), method="lm")
        self.params = np.exp(out.x)
        return self

    def step(self, state: float, prev: float, k: int, data: dict) -> float:
        c, r, g = self.params
        return state + self._rate(state, k, data, c, r, g)


# ---------------------------------------------------------------------------
# Hybrid
# ---------------------------------------------------------------------------


class Hybrid:
    """Grey box plus a learned correction on its one-step residuals."""

    name = "Hybrid (physics + learned residual)"

    def __init__(self, alpha: float = 1.0):
        self.physics = GreyBox()
        self.correction = Ridge(alpha=alpha)

    def fit(self, data: dict, idx: np.ndarray) -> "Hybrid":
        self.physics.fit(data, idx)
        base = np.array([
            self.physics.step(data["indoor"][k], data["indoor"][k - 1], k, data)
            for k in idx
        ])
        self.correction.fit(
            exogenous_features(data, idx), data["indoor"][idx + 1] - base
        )
        return self

    def step(self, state: float, prev: float, k: int, data: dict) -> float:
        base = self.physics.step(state, prev, k, data)
        f = np.array([[data["outdoor"][k], data["solar"][k], data["heat"][k],
                       np.sin(2 * np.pi * (k % 24) / 24),
                       np.cos(2 * np.pi * (k % 24) / 24)]])
        return base + float(self.correction.predict(f)[0])


MODELS = {"black_box": BlackBox, "grey_box": GreyBox, "hybrid": Hybrid}
