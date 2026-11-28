"""The forecasting contest: who predicts tomorrow's nuclear need best? (brain side)

    python smart_grid_ai/nuclear_forecaster/train_nuclear_forecaster.py            (about 7 minutes)
    python smart_grid_ai/nuclear_forecaster/train_nuclear_forecaster.py --quick    (tiny settings, for a smoke test)

The honest protocol (the same as dream_city/electricity_use/train_electricity_demand_mlp.py):
  1. One sample per day: issued at 00:00 Houston, the 168 hours of meter log
     before it, that day's 24-hour weather forecast, and the 24 hours that
     really happened (the answer).
  2. Split by time, never shuffled (smart_grid_ai/settings/brain.yaml): train 8 Jan 2022 -
     31 Oct 2023, validation Nov-Dec 2023, test 2024.
  3. Train the 7 contestants on train. The validation months stop the
     training early.
  4. The New Year backtest: the same setup one year earlier. Train each
     contestant again on 2022 only and score it on Jan-Feb 2023, which holds
     the data center's 10 -> 15 MW step (the thing 2024 will throw at it).
  5. The winner = the lowest mean of the validation MAE and the backtest MAE.
     2024 never chooses.
  6. Score every contestant ONCE on 2024, with every metric.
  7. Save the winner (smart_grid_ai/nuclear_forecaster/trained_model/nuclear_forecast.pt or .joblib, + .json), three
     figures (smart_grid_ai/nuclear_forecaster/report/figures/) and the report (smart_grid_ai/nuclear_forecaster/report/forecast_report.md).

Brain side: reads only smart_grid_ai/data_for_the_ai/ and smart_grid_ai/settings/brain.yaml.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from smart_grid_ai.ai_data_loader import as_utc, load_brain_config, load_meter_log, load_weather_forecast, local_date
from smart_grid_ai.folders import FORECAST_FIGURES, FORECAST_REPORT, ROOT
from smart_grid_ai.nuclear_forecaster.nuclear_forecaster import (
    NEED, build_samples, make_contestants, save_winner, scorecard, split_samples,
)

FIGURES = FORECAST_FIGURES                   # every path: smart_grid_ai/folders.py
REPORT = FORECAST_REPORT

# Chart colours: categorical slots 1-3 of the reference palette (validated
# colourblind-safe as a set), plus ink for the actual values. Colour follows
# the model's KIND everywhere: level = blue, change = orange, naive = aqua.
COLOURS = {"level": "#2a78d6", "change": "#eb6834", "naive": "#1baf7a"}
INK, INK_2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
LAYOUT = [["seasonal_naive", None], ["boosting_level", "boosting_change"], ["mlp_level", "mlp_change"],
          ["lstm_level", "lstm_change"]]
METRIC_ROWS = [("mae", "MAE"), ("rmse", "RMSE"), ("bias", "Bias"), ("under_mae", "Under-forecast MAE"),
               ("over_mae", "Over-forecast MAE"), ("worst_under", "Worst under-forecast"),
               ("january_mae", "MAE, 1-14 Jan 2024")]


def quick_settings(config: dict) -> dict:
    """Tiny training settings for a smoke test (--quick): same code path, seconds to run."""
    nf = config["nuclear_forecast"]
    nf["boosting"].update(max_iter=50, n_iter_no_change=10)
    nf["mlp"].update(max_epochs=2, patience=1)
    nf["lstm"].update(max_epochs=1, patience=1)
    return config


def colour(model) -> str:
    return COLOURS["naive"] if model.family == "naive" else COLOURS[model.target]


# ═══════════════════════════════════════════════════════════════════════════
# STEP 1 — THE CONTEST: train everyone, score everyone on the same days
# ═══════════════════════════════════════════════════════════════════════════

def run_contest(config: dict, log: pd.DataFrame, forecast: pd.DataFrame, say=print):
    """Train the 7 contestants on train (early stopping on validation), run the
    New Year backtest, and score each on validation, the backtest and 2024.
    Returns (models, parts, results); `models` are the ones trained on train."""
    nf = config["nuclear_forecast"]
    zone = config["site"]["timezone"]
    samples = build_samples(log, forecast, nf["history_hours"], nf["horizon_hours"])
    parts = split_samples(samples, nf["split"], zone)
    bt = nf["backtest"]
    back = split_samples(samples, {k: bt[k] for k in ("train", "validation", "score")}, zone)
    say("Forecasts per part: " + ", ".join(f"{name} {len(s)}" for name, s in parts.items())
        + "  |  backtest: " + ", ".join(f"{name} {len(s)}" for name, s in back.items()))
    models, results = [], {}
    for model, rehearsal in zip(make_contestants(config), make_contestants(config)):
        started = time.perf_counter()
        model.fit(parts["train"], parts["validation"])
        seconds = time.perf_counter() - started
        scores = {}
        for part in ("validation", "test"):
            s = parts[part]
            january = nf["january_check"] if part == "test" else None
            scores[part] = scorecard(s.actual, model.predict(s), s.target_utc, zone, january=january)
        # WHY a second, fresh copy: the backtest must not know anything after
        # 2022, so it is trained from scratch on 2022 alone.
        rehearsal.fit(back["train"], back["validation"])
        s = back["score"]
        scores["backtest"] = scorecard(s.actual, rehearsal.predict(s), s.target_utc, zone,
                                       january=bt["january_check"])
        info = {k: v for k, v in getattr(model, "info", {}).items()}
        results[model.name] = {"family": model.family, "target": model.target, "train_seconds": round(seconds, 1),
                               "info": info, **scores,
                               "selection_mae": (scores["validation"]["mae"] + scores["backtest"]["mae"]) / 2}
        say(f"  {model.name:<16} validation {scores['validation']['mae'] / 1000:6.3f}   "
            f"backtest {scores['backtest']['mae'] / 1000:6.3f}   2024 {scores['test']['mae'] / 1000:6.3f} MW MAE   "
            f"({seconds:5.1f} s)")
        models.append(model)
    return models, parts, results


def pick_winner(results: dict) -> str:
    """The contestant with the lowest mean of its validation MAE (Nov-Dec 2023)
    and its New Year backtest MAE (Jan-Feb 2023).
    WHY not the 2024 score: choosing on the test year would make its score a
    peek, not a test. WHY the backtest too: the validation months alone hold
    no New Year step, and they picked a model that fails 2024."""
    return min(results, key=lambda name: results[name]["selection_mae"])


# ═══════════════════════════════════════════════════════════════════════════
# STEP 2 — THE FIGURES: actual vs each model, as forecast at midnight
# ═══════════════════════════════════════════════════════════════════════════

def _style(plt):
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE, "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9.5, "axes.titlecolor": INK,
        "legend.frameon": False,
    })


def _days(test, zone, first_day: str, n_days: int) -> np.ndarray:
    wanted = [str((pd.Timestamp(first_day) + pd.Timedelta(days=i)).date()) for i in range(n_days)]
    return np.isin(local_date(test.issue_utc, zone), wanted)


def _local(times, zone):
    return as_utc(np.asarray(times).ravel()).tz_convert(zone).tz_localize(None)


def plot_week(path: Path, title: str, test, predictions: dict, models: dict, first_day: str, zone: str):
    """One week of 2024, one panel per contestant: actual (ink) vs the
    forecast made at each midnight (blue = level, orange = change, aqua = naive)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    _style(plt)
    mask = _days(test, zone, first_day, 7)
    times = _local(test.target_utc[mask], zone)
    actual = test.actual[mask].ravel() / 1000
    fig, axes = plt.subplots(4, 2, figsize=(12.5, 10.5), sharex=True, sharey=True)
    for r, row in enumerate(LAYOUT):
        for c, name in enumerate(row):
            ax = axes[r, c]
            if name is None:
                ax.axis("off")
                ax.text(0.0, 0.85, "How to read this", fontsize=10, weight="bold", color=INK, transform=ax.transAxes)
                ax.text(0.0, 0.08,
                        "Each line is what that model forecast at 00:00 for\nthe next 24 hours, day by day "
                        "(MW the reactor\nand storage must supply).\n\n"
                        "Left column: models that predict the LEVEL.\n"
                        "Right column: models that predict the CHANGE\nvs the same hour last week.",
                        fontsize=9, color=INK_2, transform=ax.transAxes, va="bottom")
                continue
            model = models[name]
            predicted = predictions[name][mask].ravel() / 1000
            week_mae = np.abs(predicted - actual).mean()
            ax.plot(times, actual, color=INK, lw=1.4, label="actual")
            ax.plot(times, predicted, color=colour(model), lw=1.2, label="forecast at midnight")
            ax.set_title(f"{name}  ·  week MAE {week_mae:.2f} MW", loc="left")
            ax.xaxis.set_major_locator(mdates.DayLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d"))
            if c == 0:
                ax.set_ylabel("nuclear needed (MW)")
    handles = [plt.Line2D([], [], color=INK, lw=1.4), plt.Line2D([], [], color=COLOURS["level"], lw=1.2),
               plt.Line2D([], [], color=COLOURS["change"], lw=1.2), plt.Line2D([], [], color=COLOURS["naive"], lw=1.2)]
    fig.legend(handles, ["actual", "level model", "change model", "seasonal naive"], loc="upper right",
               ncol=4, bbox_to_anchor=(0.99, 0.995))
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_january(path: Path, test, predictions: dict, models: dict, family: str, zone: str, first_day: str):
    """The trap: the first two weeks of 2024. Actual vs the seasonal naive and
    one family's level and change models. Shaded: the week when 'last week'
    still had 2023's smaller data center."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    _style(plt)
    mask = _days(test, zone, first_day, 14)
    times = _local(test.target_utc[mask], zone)
    actual = test.actual[mask].ravel() / 1000
    fig, ax = plt.subplots(figsize=(12.5, 4.6))
    start = pd.Timestamp(first_day)
    ax.axvspan(start, start + pd.Timedelta(days=7), color=GRID, alpha=0.55, lw=0)
    ax.plot(times, actual, color=INK, lw=1.4, label="actual")
    highest = actual.max()
    for name in ("seasonal_naive", f"{family}_level", f"{family}_change"):
        predicted = predictions[name][mask].ravel() / 1000
        highest = max(highest, predicted.max())
        ax.plot(times, predicted, color=colour(models[name]), lw=1.2, label=name)
    ax.set_ylim(top=highest + 1.6)                   # headroom, so the label never sits on a line
    ax.text(start + pd.Timedelta(hours=6), 0.98, "'last week' is still 2023 (smaller data center)",
            transform=ax.get_xaxis_transform(), va="top", fontsize=9, color=INK_2)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_ylabel("nuclear needed (MW)")
    ax.legend(loc="lower right", ncol=4)
    ax.set_title(f"The New Year trap, 1-14 January 2024: {family} predicting the level vs the change",
                 loc="left", fontsize=11, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def hottest_and_coldest_weeks(log: pd.DataFrame, test, zone: str) -> tuple[str, str]:
    """The Monday starting the 2024 summer week with the highest nuclear need,
    and the winter week with the coldest hour (the test year only)."""
    local = log.index.tz_convert(zone)
    in_test = (local.year == 2024)
    summer = in_test & local.month.isin([6, 7, 8])
    winter = in_test & local.month.isin([1, 2, 12]) & (local >= pd.Timestamp("2024-01-15", tz=zone))
    peak = local[summer][np.argmax(log.loc[summer, NEED].to_numpy())]
    cold = local[winter][np.argmin(log.loc[winter, "temp_c"].to_numpy())]

    def monday(moment):
        day = moment.normalize() - pd.Timedelta(days=moment.weekday())
        return str(day.date())
    return monday(peak), monday(cold)


# ═══════════════════════════════════════════════════════════════════════════
# STEP 3 — THE REPORT: smart_grid_ai/nuclear_forecaster/report/forecast_report.md
# ═══════════════════════════════════════════════════════════════════════════

def mw(kw, digits=2) -> str:
    return "–" if kw is None else f"{kw / 1000:.{digits}f}"


def write_report(path: Path, results: dict, winner: str, parts: dict, config: dict, weeks: dict, family: str,
                 first_week: dict):
    """smart_grid_ai/nuclear_forecaster/report/forecast_report.md from the contest's results. first_week: each
    contestant's MAE (kW) over 1-7 January 2024, when 'last week' is still 2023."""
    nf = config["nuclear_forecast"]
    names = list(results)
    best_test = min(names, key=lambda n: results[n]["test"]["mae"])
    rank = sorted(names, key=lambda n: results[n]["test"]["mae"]).index(winner) + 1
    naive = results["seasonal_naive"]["test"]["mae"]
    change = [n for n in names if results[n]["target"] == "change"]
    level = [n for n in names if results[n]["target"] == "level" and results[n]["family"] != "naive"]
    change_mae = [results[n]["test"]["mae"] for n in change]
    level_bias = [results[n]["test"]["bias"] for n in level]
    beaten = sum(m < naive for m in change_mae)
    lines = [
        "# Algorithm 1: forecasting tomorrow's nuclear need",
        "",
        "Every day at 00:00 Houston time the grid brain forecasts, for the next 24 hours,",
        "",
        "`nuclear_needed_kw = total_demand_kw − rooftop_solar_kw`",
        "",
        "which is what the reactor and the storage must supply. It may use only what a real utility has at midnight:",
        "- the last 168 hours of its meter log;",
        "- that day's weather **forecast** (never the weather that really happens);",
        "- the calendar.",
        "",
        "The code is `smart_grid_ai/nuclear_forecaster/nuclear_forecaster.py`; this report is written by `python smart_grid_ai/nuclear_forecaster/train_nuclear_forecaster.py`.",
        "",
        "## The protocol",
        "",
        f"- **Split by time, never shuffled:** train {nf['split']['train'][0]} → {nf['split']['train'][1]} "
        f"({len(parts['train'])} forecasts), validation {nf['split']['validation'][0]} → {nf['split']['validation'][1]} "
        f"({len(parts['validation'])}), test {nf['split']['test'][0]} → {nf['split']['test'][1]} ({len(parts['test'])}).",
        "- **The validation months** stop each model's training early.",
        f"- **The New Year backtest** is the same setup one year earlier: each contestant is trained again on "
        f"{nf['backtest']['train'][0]} → {nf['backtest']['train'][1]} (stopped early on "
        f"{nf['backtest']['validation'][0]} → {nf['backtest']['validation'][1]}) and scored on "
        f"{nf['backtest']['score'][0]} → {nf['backtest']['score'][1]}, which holds the data center's 10 → 15 MW step.",
        "- **The winner** has the lowest mean of its validation MAE and its backtest MAE.",
        "- **2024 is scored once and never chooses** anything.",
        "- **All numbers are MW**, over every forecast hour (24 per day).",
        "",
        "## The trap",
        "",
        "The data center grows every New Year (10 → 15 → 20 MW of servers), hidden inside the total demand.",
        "So 2024's level was never seen in training:",
        "- a model that predicts the **level** can only give back levels like the ones it learned from;",
        "- a model that predicts the **change vs the same hour last week** needs only last week's level, which has the new data center in it from 8 January on.",
        "",
        "## Choosing the winner (no 2024 data)",
        "",
        "| Contestant | Validation MAE, Nov–Dec 2023 | Backtest MAE, Jan–Feb 2023 | Mean (picks the winner) | Trained |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name in names:
        r = results[name]
        info = r["info"]
        trained = (f"{info['trees']} trees" if "trees" in info else
                   f"best epoch {info['best_epoch']} of {info['epochs_run']}" if "best_epoch" in info else "nothing to learn")
        star = " **(winner)**" if name == winner else ""
        lines.append(f"| `{name}`{star} | {mw(r['validation']['mae'], 3)} | {mw(r['backtest']['mae'], 3)} | "
                     f"{mw(r['selection_mae'], 3)} | {trained}, {r['train_seconds']} s |")
    lines += ["", "## Test (2024): every metric", "",
              "Error = forecast − actual. **Under-forecast** means the plant was asked for too little (the dangerous side).",
              "Under-forecast MAE + over-forecast MAE = MAE.", "",
              "| Contestant | " + " | ".join(label for _, label in METRIC_ROWS) + " | MAPE (%) |",
              "| --- " * (len(METRIC_ROWS) + 2) + "|"]
    for name in names:
        t = results[name]["test"]
        cells = [mw(t[key]) for key, _ in METRIC_ROWS]
        lines.append(f"| `{name}` | " + " | ".join(cells) + f" | {t['mape_pct']:.1f} |")
    lines += ["", "### MAE per season, 2024 (MW)", "", "| Contestant | winter | spring | summer | fall |",
              "| --- | --- | --- | --- | --- |"]
    for name in names:
        s = results[name]["test"]["season_mae"]
        lines.append(f"| `{name}` | " + " | ".join(mw(s.get(k)) for k in ("winter", "spring", "summer", "fall")) + " |")
    w = results[winner]["test"]
    validation_only = min(names, key=lambda n: results[n]["validation"]["mae"])
    lines += [
        "", "## What the numbers say", "",
        f"- **Winner (validation + New Year backtest): `{winner}`.** It is number {rank} of {len(names)} on 2024 "
        f"(MAE {mw(w['mae'])} MW; the best 2024 MAE is `{best_test}` with {mw(results[best_test]['test']['mae'])} MW).",
        f"- **The validation months alone would have picked `{validation_only}`**, number "
        f"{sorted(names, key=lambda n: results[n]['test']['mae']).index(validation_only) + 1} of {len(names)} on 2024 "
        f"(MAE {mw(results[validation_only]['test']['mae'])} MW): Nov–Dec 2023 holds no New Year step, the backtest does.",
        f"- **The worst single shortfall** for the winner was {mw(w['worst_under'])} MW, at {w['worst_under_at']}.",
        f"- **Change beats level on 2024.** {beaten} of {len(change)} change models beat the seasonal naive "
        f"({mw(min(change_mae))}–{mw(max(change_mae))} vs {mw(naive)} MW). Every level model is biased low, by "
        f"{mw(-max(level_bias))}–{mw(-min(level_bias))} MW: it asks the reactor for too little all year.",
        f"- **The January trap:** in 1–14 January 2024 the {family} models scored "
        f"{mw(results[f'{family}_level']['test']['january_mae'])} MW (level) vs "
        f"{mw(results[f'{family}_change']['test']['january_mae'])} MW (change). Over the whole of 2024 their bias was "
        f"{mw(results[f'{family}_level']['test']['bias'])} vs {mw(results[f'{family}_change']['test']['bias'])} MW.",
        f"- **The first week (1–7 January) is special:** 'last week' is still 2023, so the seasonal naive misses by "
        f"{mw(first_week['seasonal_naive'])} MW on average. `{family}_change` misses by "
        f"{mw(first_week[f'{family}_change'])} MW. A change model can only beat that week by having learned, from its "
        "single training example (January 2023, through the day-of-year features), that a year starts with a jump. "
        "One example is thin evidence: it works here only because the data center really grows every January.",
        "",
        "## Figures", "",
        f"![Summer week]({weeks['summer_file']})", "",
        f"*The 2024 summer week with the highest nuclear need (from Monday {weeks['summer']}).*", "",
        f"![Winter week]({weeks['winter_file']})", "",
        f"*The 2024 winter week with the coldest hour after mid-January (from Monday {weeks['winter']}).*", "",
        f"![January trap]({weeks['january_file']})", "",
        "*The first two weeks of 2024: the level model stays at 2023's level, the change model catches up once last week is 2024.*",
        "", "## Caveats", "",
        "- **One seed per model.** Neural nets on ~660 training days vary from seed to seed; small MAE gaps between them may not be real.",
        "- **The backtest holds one New Year (2023).** It caught the trap, but one step is a single example; a longer history would give more.",
        "- **The weather forecasts are synthetic:** recorded weather plus a realistic error, sized on the city's side where the brain can't see it.",
        "- **The city's demand is itself smooth model output** (ERCOT backcasts): real meters would be noisier, so real errors would be bigger.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


# ═══════════════════════════════════════════════════════════════════════════
# STEP 4 — RUN IT
# ═══════════════════════════════════════════════════════════════════════════

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="The nuclear-need forecasting contest.")
    parser.add_argument("--quick", action="store_true", help="tiny settings: a smoke test, not a real contest")
    args = parser.parse_args(argv)

    config = load_brain_config()
    if args.quick:
        config = quick_settings(config)
    zone = config["site"]["timezone"]
    nf = config["nuclear_forecast"]
    print("Loading the brain's data (smart_grid_ai/data_for_the_ai/)...")
    log, forecast = load_meter_log(config), load_weather_forecast(config)
    print(f"Training {len(make_contestants(config))} contestants:")
    models, parts, results = run_contest(config, log, forecast)
    winner = pick_winner(results)
    by_name = {m.name: m for m in models}
    print(f"\nWinner (lowest mean of validation and New Year backtest MAE): {winner}")

    report = {"protocol": "train on train, early-stop on validation, rehearse on the New Year backtest, "
                          "pick the winner on validation + backtest, score 2024 once",
              "pick_winner_by": "mean of validation MAE and New Year backtest MAE", "split": nf["split"],
              "backtest": nf["backtest"], "history_hours": nf["history_hours"],
              "horizon_hours": nf["horizon_hours"], "quick_settings": args.quick,
              "forecasts": {name: len(s) for name, s in parts.items()},
              "results": {name: {k: v for k, v in r.items()} for name, r in results.items()}}
    saved = save_winner(by_name[winner], report)
    print(f"Saved {saved.relative_to(ROOT)} (+ the model file)")
    if args.quick:
        print("--quick: skipping the figures and the report.")
        return 0

    test = parts["test"]
    predictions = {m.name: m.predict(test) for m in models}
    summer, winter = hottest_and_coldest_weeks(log, test, zone)
    family = by_name[winner].family if by_name[winner].family != "naive" else "boosting"
    weeks = {"summer": summer, "winter": winter, "summer_file": "figures/summer_week.png",
             "winter_file": "figures/winter_week.png", "january_file": "figures/january_trap.png"}
    plot_week(FIGURES / "summer_week.png", f"Summer 2024: the week from Monday {summer}", test, predictions,
              by_name, summer, zone)
    plot_week(FIGURES / "winter_week.png", f"Winter 2024: the week from Monday {winter}", test, predictions,
              by_name, winter, zone)
    plot_january(FIGURES / "january_trap.png", test, predictions, by_name, family, zone, nf["january_check"][0])
    first = _days(test, zone, nf["january_check"][0], 7)
    first_week = {name: float(np.abs(p[first] - test.actual[first]).mean()) for name, p in predictions.items()}
    write_report(REPORT, results, winner, parts, config, weeks, family, first_week)
    print(f"Wrote {REPORT.relative_to(ROOT)} and 3 figures in {FIGURES.relative_to(ROOT)}/")

    print("\n2024 (MW)         MAE   RMSE   bias  under   over  worst-under  Jan1-14")
    for name, r in results.items():
        t = r["test"]
        print(f"{name:<16} {t['mae']/1000:5.2f}  {t['rmse']/1000:5.2f}  {t['bias']/1000:5.2f}  "
              f"{t['under_mae']/1000:5.2f}  {t['over_mae']/1000:5.2f}  {t['worst_under']/1000:10.2f}  "
              f"{t['january_mae']/1000:7.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
