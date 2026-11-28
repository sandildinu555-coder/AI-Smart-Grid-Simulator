"""Build, judge and save the weather generators (step 5).

    python dream_city/weather/train_weather_lstm.py            # the full run (a few minutes)
    python dream_city/weather/train_weather_lstm.py --quick    # a fast check of the pipeline; saves nothing

The honest protocol, in order. 2024 is touched once, at the very end:
  1. Selection: fit the LSTM on 2022 and score its next-hour NLL on 2023 after
     every epoch; keep the best epoch count.
  2. Validation judge: with generators built from 2022 only (analog days and
     the selected LSTM), generate many years on the 2023 calendar and compare
     their climate with real 2023. Any design change may rest only on this.
  3. Refit: the LSTM on 2022-2023 with the chosen epoch count; analog days
     from 2022-2023.
  4. Test judge: generate many years on the 2024 calendar with each final
     generator and compare them with real 2024. Reported, never tuned on.
Saves dream_city/weather/trained_model/weather_lstm.pt (+ .json report), dream_city/weather/figures/step5_*.png and
dream_city/weather/figures/step5_weather_scores.json.
"""

from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np
import pandas as pd

from dream_city.time_and_sky.town_location import load_site
from dream_city.city_engine import load_dataset
from dream_city.folders import ROOT, WEATHER_FIGURES, WEATHER_LSTM
from dream_city.weather.weather_generator import (
    TRAIN_LAST_DATE,
    AnalogDaysGenerator,
    in_year,
    physics_violations,
    training_rows,
    weather_table,
    year_span,
)
from dream_city.weather.weather_quality_checks import (
    annual_comparison,
    climate_statistics,
    heat_threshold,
    monthly_bands,
    monthly_coverage,
)

FIGURES = WEATHER_FIGURES
SCORES = FIGURES / "step5_weather_scores.json"

SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COLOURS = {"analog days": "#2a78d6", "LSTM": "#eb6834", "LSTM uncalibrated": "#1baf7a"}
ANNUAL_SHOWN = [  # (statistic, label) for the report table and the annual figure
    ("temp_mean_c", "Mean temperature, C"),
    ("hottest_hour_c", "Hottest hour, C"),
    ("coldest_hour_c", "Coldest hour, C"),
    ("daily_range_c", "Mean daily range, C"),
    ("freezing_hours", "Hours below 0 C"),
    ("rain_mm", "Rain, mm"),
    ("rainy_hours_pct", "Rainy hours, %"),
    ("wet_days", "Wet days (>= 1 mm)"),
    ("longest_dry_spell_days", "Longest dry spell, days"),
    ("solar_kwh_m2", "Sunlight, kWh/m2"),
    ("heat_wave_days", "Heat-wave days"),
    ("heat_waves", "Heat waves"),
    ("longest_heat_wave_days", "Longest heat wave, days"),
    ("humidity_mean_pct", "Mean humidity, %"),
    ("cloud_mean_pct", "Mean cloud, %"),
    ("wind_mean_m_s", "Mean wind, m/s"),
    ("midnight_step_c", "Temp step at midnight, C"),
]


# ---------------------------------------------------------------- judging

def judge(year: int, real_table: pd.DataFrame, generators: dict, threshold_c: float, members: int,
          references: dict, seed: int) -> dict:
    """Generate `members` years on `year`'s calendar with every generator and
    compute the same climate statistics for them and for the real year."""
    first, n_hours = year_span(year)
    seeds = [seed + i for i in range(members)]
    result = {"year": year, "heat_threshold_c": threshold_c,
              "real": climate_statistics(real_table, threshold_c),
              "references": {y: climate_statistics(t, threshold_c) for y, t in references.items()},
              "generated": {}}
    for name, generator in generators.items():
        start = time.time()
        tables = [in_year(t, year) for t in generator.generate_many(first, n_hours, seeds)]
        violations = {}
        for table in tables:
            for rule, count in physics_violations(table).items():
                violations[rule] = violations.get(rule, 0) + count
        result["generated"][name] = {"stats": [climate_statistics(t, threshold_c) for t in tables],
                                     "violations": violations, "sample": tables[0],
                                     "seconds": round(time.time() - start, 1)}
    return result


def cycle_error(real: dict, generated: list[dict]) -> dict:
    """Mean absolute gap between the real daily cycle and the generated years' average cycle."""
    average = sum(g["daily_cycle"] for g in generated) / len(generated)
    return {column: float((average[column] - real["daily_cycle"][column]).abs().mean())
            for column in real["daily_cycle"].columns}


def summarise(result: dict) -> dict:
    """The judge's verdict as plain numbers (for the JSON report)."""
    out = {"year": result["year"], "heat_threshold_c": round(result["heat_threshold_c"], 2),
           "real": {k: round(v, 2) for k, v in result["real"]["annual"].items()},
           "references": {str(y): {k: round(v, 2) for k, v in s["annual"].items()}
                          for y, s in result["references"].items()},
           "generators": {}}
    for name, g in result["generated"].items():
        table = annual_comparison(result["real"], g["stats"])
        out["generators"][name] = {
            "annual": {stat: {"p5": round(row["p5"], 2), "median": round(row["median"], 2),
                              "p95": round(row["p95"], 2), "real_inside": bool(row["inside"])}
                       for stat, row in table.iterrows()},
            "annual_inside": f"{int(table['inside'].sum())}/{len(table)}",
            "monthly_coverage": {k: round(v, 2) for k, v in monthly_coverage(result["real"], g["stats"]).items()},
            "daily_cycle_error": {k: round(v, 2) for k, v in cycle_error(result["real"], g["stats"]).items()},
            "physics_violations": g["violations"],
            "seconds_to_generate": g["seconds"],
        }
    return out


def print_judge(result: dict, title: str):
    year = result["year"]
    names = list(result["generated"])
    refs = sorted(result["references"])
    print(f"\n{title}: {len(result['generated'][names[0]]['stats'])} generated years per generator vs real {year}"
          f"  (heat wave: >= {result['heat_threshold_c']:.1f} C for 3+ days)")
    header = f"  {'statistic':27s}" + "".join(f"{'real ' + str(y):>11s}" for y in refs) + f"{'real ' + str(year):>11s}"
    for name in names:
        header += f"   {name + ' median [5-95 %]':>32s}"
    print(header)
    comparisons = {name: annual_comparison(result["real"], result["generated"][name]["stats"]) for name in names}
    for stat, label in ANNUAL_SHOWN:
        line = f"  {label:27s}" + "".join(f"{result['references'][y]['annual'][stat]:11.1f}" for y in refs)
        line += f"{result['real']['annual'][stat]:11.1f}"
        for name in names:
            row = comparisons[name].loc[stat]
            mark = "ok" if row["inside"] else "--"
            line += f"   {row['median']:9.1f} [{row['p5']:7.1f} {row['p95']:7.1f}] {mark}"
        print(line)
    for name in names:
        g = result["generated"][name]
        inside = comparisons[name]["inside"]
        coverage = monthly_coverage(result["real"], g["stats"])
        errors = cycle_error(result["real"], g["stats"])
        print(f"  {name}: real {year} inside the band for {int(inside.sum())}/{len(inside)} annual statistics; "
              f"generated in {g['seconds']} s; physics violations {sum(g['violations'].values())}")
        print("     months inside the band: " + ", ".join(
            f"{k} {v:.0%}" for k, v in coverage.items() if k in
            ("temp_mean_c", "temp_max_c", "temp_min_c", "rain_mm", "wet_days", "solar_kwh_m2")))
        print("     daily-cycle error (mean |gap|): " + ", ".join(f"{k} {v:.2f}" for k, v in errors.items()
                                                               if not k.startswith("humidity")))


# ---------------------------------------------------------------- figures

def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK_2, length=3)


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9})
    return plt


def _save(fig, name):
    fig.savefig(FIGURES / name, dpi=130, facecolor=SURFACE)
    print(f"saved {(FIGURES / name).relative_to(ROOT)}")


def plot_monthly(result: dict):
    plt = _pyplot()
    panels = [("temp_mean_c", "Mean temperature, C"), ("temp_max_c", "Hottest hour of the month, C"),
              ("temp_min_c", "Coldest hour of the month, C"), ("rain_mm", "Rain, mm"),
              ("wet_days", "Wet days (>= 1 mm)"), ("solar_kwh_m2", "Sunlight, kWh/m2")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2))
    fig.patch.set_facecolor(SURFACE)
    months = np.arange(1, 13)
    for ax, (column, title) in zip(axes.flat, panels):
        for name, g in result["generated"].items():
            spread = monthly_bands(g["stats"], column)
            ax.fill_between(months, spread["p5"], spread["p95"], color=COLOURS[name], alpha=0.16, linewidth=0)
            ax.plot(months, spread["median"], color=COLOURS[name], linewidth=1.6,
                    label=f"{name}: median, 5-95 % band")
        ax.plot(months, result["real"]["monthly"][column].reindex(months), color=INK, linewidth=1.6,
                marker="o", markersize=3, label=f"real {result['year']}")
        ax.set_title(title, loc="left", color=INK_2, fontsize=9)
        ax.set_xticks(months, ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
        _style(ax)
    axes[0, 0].legend(frameon=False, labelcolor=INK_2, fontsize=8)
    fig.suptitle(f"Monthly climate: {len(next(iter(result['generated'].values()))['stats'])} generated years "
                 f"per generator vs real {result['year']} (never seen in training)", x=0.06, ha="left", color=INK)
    fig.tight_layout()
    _save(fig, "step5_monthly.png")
    plt.close(fig)


def plot_daily_cycle(result: dict):
    plt = _pyplot()
    panels = [("temp_summer", "Summer (Jun-Aug) temperature, C"), ("temp_winter", "Winter (Dec-Feb) temperature, C"),
              ("solar_summer", "Summer sunlight, W/m2"), ("solar_winter", "Winter sunlight, W/m2")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2))
    fig.patch.set_facecolor(SURFACE)
    for ax, (column, title) in zip(axes.flat, panels):
        for name, g in result["generated"].items():
            curves = np.stack([s["daily_cycle"][column].reindex(range(24)).to_numpy() for s in g["stats"]])
            ax.fill_between(range(24), np.percentile(curves, 5, axis=0), np.percentile(curves, 95, axis=0),
                            color=COLOURS[name], alpha=0.16, linewidth=0)
            ax.plot(range(24), curves.mean(axis=0), color=COLOURS[name], linewidth=1.6, label=f"{name}: mean, 5-95 %")
        ax.plot(range(24), result["real"]["daily_cycle"][column].reindex(range(24)), color=INK, linewidth=1.6,
                label=f"real {result['year']}")
        ax.set_title(title, loc="left", color=INK_2, fontsize=9)
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlabel("Hour of the day (Houston clock time)", color=INK_2)
        _style(ax)
    axes[0, 0].legend(frameon=False, labelcolor=INK_2, fontsize=8)
    fig.suptitle(f"The average day, generated vs real {result['year']}", x=0.06, ha="left", color=INK)
    fig.tight_layout()
    _save(fig, "step5_daily_cycle.png")
    plt.close(fig)


def plot_annual(result: dict):
    plt = _pyplot()
    shown = [("rain_mm", "Rain, mm"), ("wet_days", "Wet days (>= 1 mm)"), ("solar_kwh_m2", "Sunlight, kWh/m2"),
             ("hottest_hour_c", "Hottest hour, C"), ("heat_wave_days", "Heat-wave days"),
             ("longest_heat_wave_days", "Longest heat wave, days"), ("longest_dry_spell_days", "Longest dry spell, days"),
             ("midnight_step_c", "Temp step 23:00 -> 00:00, C")]
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.8))
    fig.patch.set_facecolor(SURFACE)
    names = list(result["generated"])
    rng = np.random.default_rng(0)
    for ax, (stat, title) in zip(axes.flat, shown):
        for i, name in enumerate(names):
            values = [s["annual"][stat] for s in result["generated"][name]["stats"]]
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(values)), values, s=12, color=COLOURS[name], alpha=0.7,
                       linewidth=0, label=f"{name} (one dot per generated year)")
        ax.axhline(result["real"]["annual"][stat], color=INK, linewidth=1.4, label=f"real {result['year']}")
        for marker, (y, ref) in zip(("^", "s"), sorted(result["references"].items())):
            ax.scatter([len(names) - 0.5], [ref["annual"][stat]], marker=marker, s=26, color=MUTED, zorder=3,
                       label=f"real {y} (training year)")
        ax.set_xticks(range(len(names)), names)
        ax.set_xlim(-0.5, len(names) - 0.2)
        ax.set_title(title, loc="left", color=INK_2, fontsize=9)
        _style(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=len(labels), frameon=False, labelcolor=INK_2, fontsize=8)
    fig.suptitle(f"Whole-year statistics: where real {result['year']} falls among generated years",
                 x=0.06, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, "step5_annual.png")
    plt.close(fig)


def plot_sample_weeks(result: dict, real_table: pd.DataFrame):
    plt = _pyplot()
    from matplotlib.dates import DateFormatter

    year = result["year"]
    weeks = {"A July week": (f"{year}-07-15", f"{year}-07-22"), "A January week": (f"{year}-01-15", f"{year}-01-22")}
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.2))
    fig.patch.set_facecolor(SURFACE)
    for row, (title, (first, last)) in enumerate(weeks.items()):
        start = pd.Timestamp(first, tz="America/Chicago")
        end = pd.Timestamp(last, tz="America/Chicago")
        for col, (column, unit) in enumerate((("temp_c", "temperature, C"), ("solar_w_m2", "sunlight, W/m2"))):
            ax = axes[row, col]
            for name, g in result["generated"].items():
                sample = g["sample"]
                local = sample.index.tz_convert("America/Chicago")
                keep = (local >= start) & (local < end)
                ax.plot(local[keep], sample.loc[keep, column], color=COLOURS[name], linewidth=1.2,
                        label=f"generated ({name})")
            local = real_table.index.tz_convert("America/Chicago")
            keep = (local >= start) & (local < end)
            ax.plot(local[keep], real_table.loc[keep, column], color=INK, linewidth=1.2, label=f"real {year}")
            ax.set_title(f"{title}: {unit}", loc="left", color=INK_2, fontsize=9)
            ax.xaxis.set_major_formatter(DateFormatter("%d %b", tz="America/Chicago"))
            _style(ax)
    axes[0, 0].legend(frameon=False, labelcolor=INK_2, fontsize=8)
    fig.suptitle("A week of weather: real vs one generated year of each kind (they SHOULD differ day by day)",
                 x=0.06, ha="left", color=INK)
    fig.tight_layout()
    _save(fig, "step5_sample_weeks.png")
    plt.close(fig)


def plot_training(history: list[dict], best_epoch: int):
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    fig.patch.set_facecolor(SURFACE)
    epochs = [h["epoch"] for h in history]
    ax.plot(epochs, [h["train_nll"] for h in history], color="#2a78d6", linewidth=1.5, label="training (2022)")
    ax.plot(epochs, [h["val_nll"] for h in history], color="#eb6834", linewidth=1.5, label="validation (2023)")
    ax.axvline(best_epoch, color=MUTED, linewidth=1, linestyle="--")
    ax.text(best_epoch, ax.get_ylim()[1], f" best: epoch {best_epoch}", color=INK_2, va="top", fontsize=8)
    ax.set_xlabel("Epoch", color=INK_2)
    ax.set_title("LSTM next-hour NLL per hour (lower = the real next hour looked more probable)",
                 loc="left", color=INK_2, fontsize=9)
    _style(ax)
    ax.legend(frameon=False, labelcolor=INK_2)
    fig.tight_layout()
    _save(fig, "step5_training.png")
    plt.close(fig)


# ---------------------------------------------------------------- main

def main(argv=None):
    from dream_city.weather.weather_lstm import LSTMWeatherGenerator

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--members", type=int, default=20, help="generated years per generator and judge")
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=25, help="stop after this many epochs without a better 2023 score")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--quick", action="store_true", help="3 epochs, 3 years each; saves nothing")
    parser.add_argument("--plots-only", action="store_true",
                        help="no training: redraw the 2024 figures from the saved LSTM (same seeds, same numbers)")
    args = parser.parse_args(argv)
    if args.quick:
        args.max_epochs, args.members = 3, 3
    started = time.time()

    site = load_site()
    table = weather_table(load_dataset(), site)
    year_2022 = training_rows(table, "2022-01-01", "2022-12-31")
    year_2023 = training_rows(table, "2023-01-01", "2023-12-31")
    train = training_rows(table, "2022-01-01", TRAIN_LAST_DATE)

    if args.plots_only:
        saved = json.loads(SCORES.read_text())
        test = judge(2024, in_year(table, 2024),
                     {"analog days": AnalogDaysGenerator(train, site), "LSTM": LSTMWeatherGenerator.load(site)},
                     heat_threshold(train), saved["members"], {2022: in_year(table, 2022), 2023: in_year(table, 2023)},
                     saved["seed"])
        for name, verdict in summarise(test)["generators"].items():
            same = verdict["annual"] == saved["test_2024"]["generators"][name]["annual"]
            print(f"{name}: real 2024 inside {verdict['annual_inside']} "
                  f"({'identical to' if same else 'DIFFERENT from'} the saved run's numbers)")
        draw_figures(test, in_year(table, 2024), saved["selection"]["history"], saved["selection"]["best_epoch"])
        return 0

    # 1. Selection: how many epochs? Fit on 2022, score the next hour of 2023.
    print(f"1. Selection: LSTM (hidden {args.hidden}) fitted on 2022, next-hour NLL scored on 2023 every epoch")
    selection = LSTMWeatherGenerator.fit(
        year_2022, site, epochs=args.max_epochs, validation=year_2023, patience=args.patience, seed=args.seed,
        hidden=args.hidden,
        log=lambda e: print(f"   epoch {e['epoch']:3d}  train {e['train_nll']:7.3f}  2023 {e['val_nll']:7.3f}")
        if e["epoch"] % 10 == 0 or e["epoch"] <= 2 else None)
    best_epochs = selection.report["best_epoch"]
    print(f"   best epoch {best_epochs} (2023 NLL {min(h['val_nll'] for h in selection.report['history']):.3f})")

    # 2. Validation judge: 2022-only generators vs real 2023. The LSTM also runs
    #    without its drift calibration, to show what the calibration does.
    uncalibrated = copy.copy(selection)
    uncalibrated.shifts = {}
    validation = judge(2023, in_year(table, 2023),
                       {"analog days": AnalogDaysGenerator(year_2022, site), "LSTM": selection,
                        "LSTM uncalibrated": uncalibrated},
                       heat_threshold(year_2022), args.members, {2022: in_year(table, 2022)}, args.seed)
    print_judge(validation, "2. Validation judge (generators built from 2022 only)")

    # 3. Refit on both training years.
    print(f"\n3. Refit: LSTM on 2022-2023 for {best_epochs} epochs; analog days from 2022-2023")
    final = LSTMWeatherGenerator.fit(train, site, epochs=best_epochs, seed=args.seed, hidden=args.hidden)
    analog = AnalogDaysGenerator(train, site)

    # 4. Test judge, once: the final generators vs real 2024.
    test = judge(2024, in_year(table, 2024), {"analog days": analog, "LSTM": final},
                 heat_threshold(train), args.members, {2022: in_year(table, 2022), 2023: in_year(table, 2023)},
                 args.seed)
    if args.quick:
        # A pipeline check only: its 2024 numbers stay hidden so they can't steer any design choice.
        print(f"\n4. Test judge ran (2024 numbers hidden in --quick). Nothing saved ({time.time() - started:.0f} s)")
        return 0
    print_judge(test, "4. Test judge (final generators vs 2024, never used for any choice)")

    report = {
        "protocol": "select epochs on 2022->2023 next-hour NLL; judge 2022-only generators on 2023; "
                    "refit on 2022-2023; judge once on 2024",
        "members": args.members, "seed": args.seed,
        "selection": {"hidden": args.hidden, "best_epoch": best_epochs,
                      "history": selection.report["history"]},
        "validation_2023": summarise(validation),
        "test_2024": summarise(test),
    }
    final.report.update({"selection_best_epoch": best_epochs, "trained_on": "2022-01-01..2023-12-31",
                         "test_2024_annual_inside": report["test_2024"]["generators"]["LSTM"]["annual_inside"]})
    final.save(WEATHER_LSTM)
    print(f"\nsaved {WEATHER_LSTM.relative_to(ROOT)} (+ .json)")
    FIGURES.mkdir(parents=True, exist_ok=True)
    SCORES.write_text(json.dumps(report, indent=2))
    print(f"saved {SCORES.relative_to(ROOT)}")
    draw_figures(test, in_year(table, 2024), selection.report["history"], best_epochs)
    print(f"done in {time.time() - started:.0f} s")
    return 0


def draw_figures(test: dict, real_2024: pd.DataFrame, history: list[dict], best_epoch: int):
    plot_training(history, best_epoch)
    plot_monthly(test)
    plot_daily_cycle(test)
    plot_annual(test)
    plot_sample_weeks(test, real_2024)


if __name__ == "__main__":
    raise SystemExit(main())
