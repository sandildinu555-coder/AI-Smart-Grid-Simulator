"""Train, compare and save the demand model: weather + time -> per-house kW and business kW.

    python dream_city/electricity_use/train_electricity_demand_mlp.py

The honest protocol, in order:
  1. Choose each model's settings by training on 2022 and scoring on 2023.
  2. Refit every chosen model on 2022-2023 (the training years).
  3. Score each model ONCE on 2024 (the test year): MAE, RMSE, MAPE.
  4. Slider test: sweep temperature from -10 to 45 C with everything else fixed;
     demand must make a smooth hockey stick and never go negative.
  5. The winner = best 2023 (validation) score among the models that pass the
     slider test. 2024 confirms it; 2024 never chooses it.
Then it saves dream_city/electricity_use/trained_model/demand_model.joblib (+ .json report) and three figures in
dream_city/electricity_use/figures/.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from dream_city.electricity_use.electricity_demand_mlp import (
    TARGETS, BoostedDemand, MLPDemand, ProfileBaseline, StructuredMLPDemand, mae, mape, rmse, save, targets,
)
from dream_city.city_engine import load_dataset
from dream_city.folders import DEMAND_MODEL, ELECTRICITY_FIGURES, ROOT

MODEL_PATH = DEMAND_MODEL                    # every path: dream_city/folders.py
FIGURES = ELECTRICITY_FIGURES
WEATHER_COLUMNS = ["temp_c", "humidity_pct", "precip_mm", "cloud_pct", "solar_w_m2", "wind_m_s"]
SWEEP = np.arange(-10.0, 45.01, 0.5)


def years(table, first, last):
    return table[(table["date"] >= f"{first}-01-01") & (table["date"] <= f"{last}-12-31")]


def score(y, predicted):
    """Every metric for both targets, plus one number to rank by: the mean
    MAE of the two targets, each divided by its own average (so kW of one house
    and kW of five buildings count the same)."""
    out = {}
    for name in TARGETS:
        out[name] = {"MAE": mae(y[name], predicted[name]), "RMSE": rmse(y[name], predicted[name]),
                     "MAPE_%": mape(y[name], predicted[name])}
    out["rank"] = float(np.mean([out[name]["MAE"] / y[name].mean() for name in TARGETS]))
    return out


def seasonal_naive(full_y, index):
    """The classic seasonal-naive forecast: the same hour one week earlier (168 h).
    It uses REAL past demand, which the engine never has for invented weather,
    so it is a forecasting reference, not an engine candidate."""
    return full_y.shift(168).reindex(index)


# ---------------------------------------------------------------- slider test

def slider_rows(reference_hour, temps):
    """For each temperature: a week of steady weather at that temperature ending at
    reference_hour ("it has been this hot all week"), with everything else fixed."""
    from dream_city.electricity_use.electricity_demand_mlp import make_features

    hours = pd.date_range(end=reference_hour, periods=168, freq="h")
    fixed = {"humidity_pct": 65.0, "precip_mm": 0.0, "cloud_pct": 30.0, "solar_w_m2": 250.0, "wind_m_s": 3.0}
    rows = []
    for temp in temps:
        week = pd.DataFrame({"temp_c": temp, **fixed}, index=hours)
        rows.append(make_features(week).iloc[[-1]])
    frame = pd.concat(rows)
    frame.index = pd.Index(temps, name="temp_c")
    return frame


def slider_test(model, features):
    """Hockey stick, never negative, never jumps. Returns (verdict per target, curves)."""
    if isinstance(model, ProfileBaseline):                 # no weather input at all: a flat line
        curves = pd.DataFrame({name: np.full(len(features), np.nan) for name in TARGETS}, index=features.index)
        return {name: {"passes": False, "why": "no temperature input: flat"} for name in TARGETS}, curves
    curves = model.predict_features(features)
    curves.index = features.index
    verdicts = {}
    for name in TARGETS:
        values = curves[name].to_numpy()
        low_t = float(features.index[int(np.argmin(values))])
        span = values.max() - values.min()
        steps = np.abs(np.diff(values))
        # A JUMP is a step that stands out from the steps on either side of it
        # (a staircase or a cliff). A steep but smooth slope has neighbours just
        # as big, so it doesn't count. Measured as a share of the curve's range.
        neighbours = np.maximum(np.r_[0.0, steps[:-1]], np.r_[steps[1:], 0.0])
        jump = float(np.max(steps - neighbours) / span) if span > 0 else 0.0
        checks = {
            "never_negative": bool(values.min() >= 0),
            "hot_end_up": bool(values[-1] >= 1.15 * values.min()),
            "no_jumps": bool(jump <= 0.02),
        }
        if name == "per_house_kw":
            # Homes heat and cool: both arms of the hockey stick, lowest in mild weather,
            # and each arm only ever rises as you move away from the 18-22 C comfort band
            # (a dip below the comfort level at 15 C would mean "colder = less heating").
            temps = np.asarray(features.index)
            tolerance = 0.005 * span
            cold, hot = values[temps <= 18.0], values[temps >= 22.0]
            checks["cold_end_up"] = bool(values[0] >= 1.15 * values.min())
            checks["lowest_in_mild_weather"] = bool(10.0 <= low_t <= 28.0)
            checks["arms_rise_away_from_comfort"] = bool(np.all(np.diff(cold) <= tolerance)
                                                         and np.all(np.diff(hot) >= -tolerance))
        else:
            # The facilities' ERCOT shapes barely react to cold (little electric
            # heating), so only the air-conditioning arm is required; the cold end
            # is reported, not forced.
            hot = np.asarray(features.index) >= 22.0
            checks["never_falls_when_hot"] = bool(np.all(np.diff(values[hot]) >= -1e-9))
        verdicts[name] = {**checks, "passes": all(checks.values()), "lowest_at_c": low_t,
                          "jump_share": jump, "steepest_step_share": float(steps.max() / span) if span > 0 else 0.0,
                          "at_minus_10": float(values[0]), "minimum": float(values.min()), "at_45": float(values[-1])}
    return verdicts, curves


# ---------------------------------------------------------------- main

def main():
    table = load_dataset()
    y_all = targets(table)
    weather = table[WEATHER_COLUMNS]
    fit_2022, valid_2023 = years(table, 2022, 2022).index, years(table, 2023, 2023).index
    train, test = years(table, 2022, 2023).index, years(table, 2024, 2024).index
    print(f"train {len(train):,} h (2022-2023: fit 2022 {len(fit_2022):,} + validate 2023 {len(valid_2023):,}), "
          f"test 2024 {len(test):,} h")

    # 1. Settings, chosen on 2022 -> 2023 -----------------------------------------
    print("\n1. Choosing settings: train on 2022, score on 2023")
    validation = {}
    validation["profile"] = score(y_all.loc[valid_2023], ProfileBaseline().fit(weather.loc[fit_2022], y_all.loc[fit_2022])
                                  .predict(weather.loc[valid_2023]))
    validation["seasonal_naive"] = score(y_all.loc[valid_2023], seasonal_naive(y_all, valid_2023))

    best_boost = None
    for lr in (0.05, 0.1):
        for leaves in (15, 31):
            model = BoostedDemand(learning_rate=lr, max_leaf_nodes=leaves).fit(weather.loc[fit_2022], y_all.loc[fit_2022])
            s = score(y_all.loc[valid_2023], model.predict(weather.loc[valid_2023]))
            print(f"   boosting lr={lr} leaves={leaves}: rank {s['rank']:.4f}")
            if best_boost is None or s["rank"] < best_boost[1]["rank"]:
                best_boost = ((lr, leaves), s)
    validation["boosting"] = best_boost[1]

    best_epochs = {}
    for key, cls in (("mlp", MLPDemand), ("structured_mlp", StructuredMLPDemand)):
        trial = cls(epochs=80).fit(weather.loc[fit_2022], y_all.loc[fit_2022],
                                   validation=(weather.loc[valid_2023], y_all.loc[valid_2023]))
        best_epochs[key] = int(np.argmin(trial.history)) + 1
        chosen = cls(epochs=best_epochs[key]).fit(weather.loc[fit_2022], y_all.loc[fit_2022])
        validation[key] = score(y_all.loc[valid_2023], chosen.predict(weather.loc[valid_2023]))
    print(f"   boosting best: lr={best_boost[0][0]} leaves={best_boost[0][1]}; "
          f"MLP best: {best_epochs['mlp']} epochs; structured MLP best: {best_epochs['structured_mlp']} epochs")

    # 2. Refit on 2022-2023, 3. score once on 2024 --------------------------------
    print("\n2-3. Refit on 2022-2023, score once on 2024")
    models = {
        "profile": ProfileBaseline().fit(weather.loc[train], y_all.loc[train]),
        "boosting": BoostedDemand(learning_rate=best_boost[0][0], max_leaf_nodes=best_boost[0][1])
        .fit(weather.loc[train], y_all.loc[train]),
        "mlp": MLPDemand(epochs=best_epochs["mlp"]).fit(weather.loc[train], y_all.loc[train]),
        "structured_mlp": StructuredMLPDemand(epochs=best_epochs["structured_mlp"]).fit(weather.loc[train],
                                                                                         y_all.loc[train]),
    }
    test_scores = {name: score(y_all.loc[test], model.predict(weather.loc[test])) for name, model in models.items()}
    test_scores["seasonal_naive"] = score(y_all.loc[test], seasonal_naive(y_all, test))

    # 4. Slider test ----------------------------------------------------------------
    reference = pd.Timestamp("2024-04-17 18:00", tz="America/Chicago").tz_convert("UTC")   # a Wednesday evening
    features = slider_rows(reference, SWEEP)
    sliders, curves = {}, {}
    for name, model in models.items():
        sliders[name], curves[name] = slider_test(model, features)

    # 5. The winner -------------------------------------------------------------------
    candidates = [name for name in ("boosting", "mlp", "structured_mlp")
                  if all(sliders[name][t]["passes"] for t in TARGETS)]
    if not candidates:
        print("No model passes the slider test; keeping the best validation score anyway.")
        candidates = ["boosting", "mlp", "structured_mlp"]
    winner = min(candidates, key=lambda name: validation[name]["rank"])

    print_table(validation, test_scores, sliders, winner)
    report = {"winner": winner, "validation_2023": validation, "test_2024": test_scores, "slider_test": sliders,
              "settings": {"boosting": {"learning_rate": best_boost[0][0], "max_leaf_nodes": best_boost[0][1]},
                           "mlp": {"hidden": 64, "epochs": best_epochs["mlp"]},
                           "structured_mlp": {"hidden": 64, "epochs": best_epochs["structured_mlp"]}},
              "features": list(features.columns), "trained_on": "2022-01-01..2023-12-31 (Houston time)"}
    save(models[winner], report, MODEL_PATH)
    (FIGURES / "step3_demand_scores.json").parent.mkdir(parents=True, exist_ok=True)
    (FIGURES / "step3_demand_scores.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nsaved {MODEL_PATH.relative_to(ROOT)} (winner: {winner})")

    plot_sliders(curves, sliders)
    plot_test_week(models, winner, weather, y_all)
    return 0


def print_table(validation, test_scores, sliders, winner):
    names = {"profile": "Profile baseline (hour x weekday x season)",
             "seasonal_naive": "Seasonal naive, y(t-168 h)*",
             "boosting": "HistGradientBoosting", "mlp": "MLP (PyTorch)",
             "structured_mlp": "Structured MLP (PyTorch, hockey stick by design)"}
    print("\n| Model | 2023 rank | 2024 MAE house kW | 2024 RMSE house kW | 2024 MAPE house % "
          "| 2024 MAE business kW | 2024 RMSE business kW | 2024 MAPE business % | Slider test |")
    print("|---|---|---|---|---|---|---|---|---|")
    for key in ("profile", "seasonal_naive", "boosting", "mlp", "structured_mlp"):
        t = test_scores[key]
        slider = ("-" if key == "seasonal_naive"
                  else "pass" if all(sliders[key][x]["passes"] for x in TARGETS) else "fail")
        mark = " **winner**" if key == winner else ""
        print(f"| {names[key]}{mark} | {validation[key]['rank']:.4f} "
              f"| {t['per_house_kw']['MAE']:.3f} | {t['per_house_kw']['RMSE']:.3f} | {t['per_house_kw']['MAPE_%']:.1f} "
              f"| {t['business_kw']['MAE']:.1f} | {t['business_kw']['RMSE']:.1f} | {t['business_kw']['MAPE_%']:.1f} "
              f"| {slider} |")
    print("* uses real demand from a week earlier: a forecasting reference the engine can't use.")
    for key in ("boosting", "mlp", "structured_mlp"):
        for target in TARGETS:
            v = sliders[key][target]
            failed = [k for k, ok in v.items() if isinstance(ok, bool) and not ok and k != "passes"]
            verdict = "PASS" if v["passes"] else "FAIL " + ", ".join(failed)
            print(f"   slider {key:14s} {target:12s}: {verdict}  "
                  f"-10C {v['at_minus_10']:.3f}  min {v['minimum']:.3f} at {v['lowest_at_c']:.1f}C  "
                  f"45C {v['at_45']:.3f}  jump {v['jump_share']:.1%}, steepest step {v['steepest_step_share']:.1%}")


# ---------------------------------------------------------------- figures

def _style(ax):
    ax.set_facecolor("#fcfcfb")
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors="#898781", labelcolor="#52514e", length=3)


def plot_sliders(curves, sliders):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9})
    colours = {"boosting": "#2a78d6", "mlp": "#eb6834", "structured_mlp": "#1baf7a"}
    labels = {"boosting": "HistGradientBoosting", "mlp": "MLP (PyTorch)", "structured_mlp": "Structured MLP"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.patch.set_facecolor("#fcfcfb")
    for ax, target, unit in zip(axes, TARGETS, ("One house, kW", "Five facilities, kW")):
        for name, colour in colours.items():
            verdict = "pass" if sliders[name][target]["passes"] else "FAIL"
            ax.plot(curves[name].index, curves[name][target], color=colour, linewidth=1.8,
                    label=f"{labels[name]} ({verdict})")
        ax.axvspan(18, 22, color="#e1e0d9", alpha=0.5, linewidth=0)
        ax.set_title(f"{unit}: temperature swept -10 to 45 C", loc="left", color="#52514e", fontsize=9)
        ax.set_xlabel("Temperature, held for the past week (C)", color="#52514e")
        _style(ax)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, labelcolor="#52514e")
    fig.suptitle("Slider test: a Wednesday 18:00 in April, everything but temperature fixed (shaded: 18-22 C comfort band)",
                 x=0.06, ha="left", color="#0b0b0b")
    fig.tight_layout()
    fig.savefig(FIGURES / "step3_slider_test.png", dpi=130, facecolor="#fcfcfb")
    plt.close(fig)
    print(f"saved {(FIGURES / 'step3_slider_test.png').relative_to(ROOT)}")


def plot_test_week(models, winner, weather, y_all):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9})
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=False)
    fig.patch.set_facecolor("#fcfcfb")
    weeks = {"July 2024 (test year)": ("2024-07-22", "2024-07-29"),
             "January 2024 freeze (test year)": ("2024-01-13", "2024-01-20")}
    for ax, (title, (first, last)) in zip(axes, weeks.items()):
        start = pd.Timestamp(first, tz="America/Chicago").tz_convert("UTC")
        end = pd.Timestamp(last, tz="America/Chicago").tz_convert("UTC")
        index = weather.index[(weather.index >= start) & (weather.index < end)]
        local = index.tz_convert("America/Chicago")
        ax.plot(local, y_all.loc[index, "per_house_kw"], color="#0b0b0b", linewidth=1.4, label="Actual (dataset)")
        ax.plot(local, models[winner].predict(weather.loc[index])["per_house_kw"], color="#2a78d6",
                linewidth=1.4, label=f"Winner: {winner}")
        ax.plot(local, models["profile"].predict(weather.loc[index])["per_house_kw"], color="#eb6834",
                linewidth=1.2, label="Profile baseline")
        ax.set_title(f"{title}: one house's demand, kW", loc="left", color="#52514e", fontsize=9)
        _style(ax)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, labelcolor="#52514e", ncols=3)
    fig.suptitle("Demand model on unseen 2024 weeks", x=0.06, ha="left", color="#0b0b0b")
    fig.tight_layout()
    fig.savefig(FIGURES / "step3_test_weeks.png", dpi=130, facecolor="#fcfcfb")
    plt.close(fig)
    print(f"saved {(FIGURES / 'step3_test_weeks.png').relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
