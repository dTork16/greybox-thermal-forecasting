"""
Evaluation.

Two things matter here and both are easy to get wrong.

1. The train/test split is by *time*, never at random. Indoor temperature is
   strongly autocorrelated, so a random split would put a reading from 13:00
   in training and 14:00 in test, and every model would look excellent for
   reasons that have nothing to do with forecasting.

2. Multi-step forecasts are run closed-loop. The model is given the true
   temperature once at the start of a window, then must run on its own
   predictions for the rest of the horizon. Future weather and the heating
   schedule are treated as known, which is realistic: a forecast and a
   timetable are both available in advance. Past indoor temperature is not
   fed back.
"""

from __future__ import annotations

import numpy as np


def time_split(n: int, train_frac: float = 0.6) -> tuple[np.ndarray, np.ndarray]:
    """Indices for training and testing, split chronologically.

    The first index is skipped because features use a one-step lag, and the
    last is skipped because the target is one step ahead.
    """
    cut = int(n * train_frac)
    train = np.arange(1, cut - 1)
    test = np.arange(cut, n - 1)
    return train, test


def one_step_rmse(model, data: dict, idx: np.ndarray) -> float:
    pred = np.array([
        model.step(data["indoor"][k], data["indoor"][k - 1], k, data) for k in idx
    ])
    return float(np.sqrt(np.mean((pred - data["indoor_true"][idx + 1]) ** 2)))


def rolling_forecast(
    model, data: dict, idx: np.ndarray, horizon: int, stride: int = 6
) -> tuple[float, np.ndarray]:
    """Closed-loop forecast error over many windows.

    Returns the RMSE across all windows and the mean absolute error as a
    function of lead time.
    """
    starts = np.arange(idx[0], idx[-1] - horizon, stride)
    errs = np.zeros((len(starts), horizon))

    for i, s in enumerate(starts):
        state, prev = data["indoor"][s], data["indoor"][s - 1]
        for h in range(horizon):
            nxt = model.step(state, prev, s + h, data)
            nxt = float(np.clip(nxt, -30.0, 70.0))  # guard against divergence
            errs[i, h] = nxt - data["indoor_true"][s + h + 1]
            prev, state = state, nxt

    return float(np.sqrt(np.mean(errs**2))), np.abs(errs).mean(axis=0)


def evaluate(model, data: dict, test_idx: np.ndarray, horizons=(1, 6, 12, 24)) -> dict:
    out = {"one_step_rmse": one_step_rmse(model, data, test_idx)}
    for h in horizons:
        if h == 1:
            continue
        rmse, _ = rolling_forecast(model, data, test_idx, h)
        out[f"rmse_{h}h"] = rmse
    return out
