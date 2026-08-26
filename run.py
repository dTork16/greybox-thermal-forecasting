"""
Run the whole study.

    python run.py

Takes a few seconds. Writes figures/ and results.json and prints the tables.
"""

from __future__ import annotations

import json
import pathlib
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.evaluate import one_step_rmse, rolling_forecast, time_split  # noqa: E402
from src.models import MODELS  # noqa: E402
from src.simulate import simulate  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 160, "font.size": 9, "axes.grid": True,
    "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
})
COLORS = {"black_box": "#1f77b4", "grey_box": "#c1272d", "hybrid": "#2ca02c"}
LABELS = {"black_box": "Black box", "grey_box": "Grey box", "hybrid": "Hybrid"}
TRAIN_DAYS = 30
HORIZON = 24
COLD_OFFSET = -9.0


def main() -> None:
    t0 = time.time()
    mild = simulate(n_days=60, seed=0)
    cold = simulate(n_days=20, seed=7, temp_offset=COLD_OFFSET)

    n = len(mild["hour"])
    _, test = time_split(n, train_frac=0.6)
    train = np.arange(1, TRAIN_DAYS * 24)
    cold_test = np.arange(25, len(cold["hour"]) - 25)

    print(f"Training climate  : mean outdoor {mild['outdoor'].mean():.1f} C")
    print(f"Test climate      : mean outdoor {cold['outdoor'].mean():.1f} C")
    print(f"Training data     : {TRAIN_DAYS} days hourly\n")

    fitted = {k: cls().fit(mild, train) for k, cls in MODELS.items()}
    c, r, g = fitted["grey_box"].params
    print(f"Recovered 1R1C parameters: C={c:.2f} kWh/K, R={r:.2f} K/kW, g={g:.2f} kW\n")

    # ---- Experiment 1: in-distribution vs shifted climate ---------------
    results = {}
    for k, m in fitted.items():
        in_rmse, in_curve = rolling_forecast(m, mild, test, HORIZON)
        ood_rmse, ood_curve = rolling_forecast(m, cold, cold_test, HORIZON)
        results[k] = {
            "one_step_rmse": one_step_rmse(m, mild, test),
            "in_distribution_24h": in_rmse,
            "shifted_climate_24h": ood_rmse,
            "degradation_factor": ood_rmse / in_rmse,
            "_in_curve": in_curve.tolist(),
            "_ood_curve": ood_curve.tolist(),
        }

    hdr = f"{'model':<12s}{'1 h':>9s}{'24 h same':>12s}{'24 h colder':>13s}{'degradation':>13s}"
    print(hdr)
    print("-" * len(hdr))
    for k in MODELS:
        s = results[k]
        print(f"{LABELS[k]:<12s}{s['one_step_rmse']:>9.2f}"
              f"{s['in_distribution_24h']:>12.2f}{s['shifted_climate_24h']:>13.2f}"
              f"{s['degradation_factor']:>12.1f}x")
    print("\nRMSE in degrees C. Lower is better.\n")

    # ---- Experiment 2: how much training data ---------------------------
    sizes = [1, 2, 3, 7, 14, 30]
    sweep = {k: [] for k in MODELS}
    for days in sizes:
        sub = np.arange(1, days * 24)
        for k, cls in MODELS.items():
            m = cls().fit(mild, sub)
            sweep[k].append(rolling_forecast(m, mild, test, HORIZON)[0])

    hdr2 = f"{'training days':<16s}" + "".join(f"{LABELS[k]:>12s}" for k in MODELS)
    print(hdr2)
    print("-" * len(hdr2))
    for i, d in enumerate(sizes):
        print(f"{d:<16d}" + "".join(f"{sweep[k][i]:>12.2f}" for k in MODELS))
    print("\n24-hour forecast RMSE, same climate as training.\n")

    json.dump(
        {"results": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                     for k, v in results.items()},
         "data_sweep": {"days": sizes, **sweep},
         "greybox_params": {"C_kWh_per_K": c, "R_K_per_kW": r, "g_kW": g}},
        open(ROOT / "results.json", "w"), indent=2,
    )

    # ---- figures --------------------------------------------------------
    fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    h = slice(0, 14 * 24)
    ax[0].plot(mild["hour"][h] / 24, mild["indoor_true"][h], color="#222", lw=1.4,
               label="indoor")
    ax[0].plot(mild["hour"][h] / 24, mild["outdoor"][h], color="#888", lw=1.0,
               label="outdoor")
    ax[0].set(ylabel="temperature [C]",
              title="Building thermal response, first 14 days")
    ax[0].legend(ncol=2)
    ax[1].plot(mild["hour"][h] / 24, mild["heat"][h], color="#c1272d", lw=1.0,
               label="heating [kW]")
    ax[1].plot(mild["hour"][h] / 24, mild["solar"][h] * 3, color="#e8a33d", lw=1.0,
               label="solar, scaled")
    ax[1].set(xlabel="day", ylabel="input", title="Driving inputs")
    ax[1].legend(ncol=2)
    fig.tight_layout()
    fig.savefig(FIGS / "01_data.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    lead = np.arange(1, HORIZON + 1)
    for k in MODELS:
        ax[0].plot(lead, results[k]["_in_curve"], "o-", ms=3, color=COLORS[k],
                   label=LABELS[k])
        ax[1].plot(lead, results[k]["_ood_curve"], "o-", ms=3, color=COLORS[k],
                   label=LABELS[k])
    ax[0].set(xlabel="lead time [h]", ylabel="mean abs. error [C]",
              title="Same climate as training")
    ax[1].set(xlabel="lead time [h]", title=f"{abs(COLD_OFFSET):.0f} C colder climate")
    ax[0].set_yscale("log")
    ax[0].legend()
    ax[1].legend()
    fig.suptitle("Forecast error growth: the black box only holds up in-distribution",
                 y=1.02)
    fig.tight_layout()
    fig.savefig(FIGS / "02_extrapolation.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    w = 0.26
    for i, k in enumerate(MODELS):
        ax[0].bar(np.arange(2) + (i - 1) * w,
                  [results[k]["in_distribution_24h"],
                   results[k]["shifted_climate_24h"]],
                  w, color=COLORS[k], label=LABELS[k])
    ax[0].set(xticks=[0, 1], xticklabels=["same climate", "colder climate"],
              ylabel="24 h RMSE [C]", title="Robustness to a shift in conditions")
    ax[0].legend(fontsize=8)
    for k in MODELS:
        ax[1].plot(sizes, sweep[k], "o-", ms=4, color=COLORS[k], label=LABELS[k])
    ax[1].set(xlabel="days of training data", ylabel="24 h RMSE [C]", xscale="log",
              title="Effect of training-set size, same climate")
    ax[1].set_xticks(sizes)
    ax[1].set_xticklabels(sizes)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "03_summary.png", bbox_inches="tight")
    plt.close(fig)

    print(f"Figures written to {FIGS}")
    print(f"Total runtime: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
