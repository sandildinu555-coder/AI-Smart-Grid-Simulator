"""Judging generated weather: the climate statistics (step 5)."""

import numpy as np
import pandas as pd
import pytest

from smart_grid.virtual_city_engine.weather_statistics import (
    annual_comparison,
    climate_statistics,
    daily_summary,
    heat_threshold,
    runs,
)


def days_of_weather(t_max, rain_mm, first="2023-07-01"):
    """Hourly weather where each Houston day has the given hottest hour and rain total."""
    hours = pd.date_range(pd.Timestamp(first, tz="America/Chicago").tz_convert("UTC"),
                          periods=24 * len(t_max), freq="h", name="hour_utc")
    temp = np.repeat(np.asarray(t_max, float), 24) - 8.0
    temp[15::24] = t_max                                    # 15:00 is each day's hottest hour
    rain = np.zeros(len(hours))
    rain[12::24] = rain_mm                                  # all of a day's rain at noon
    return pd.DataFrame({"temp_c": temp, "humidity_pct": 70.0, "precip_mm": rain, "cloud_pct": 40.0,
                         "solar_w_m2": 100.0, "wind_m_s": 3.0}, index=hours)


def test_runs_counts_consecutive_trues():
    assert runs([True, True, False, True, False, False, True, True, True]) == [2, 1, 3]
    assert runs([False, False]) == []


def test_heat_waves_need_three_hot_days_in_a_row():
    t_max = [41, 41, 41, 30, 41, 41, 30, 41, 41, 41, 41, 30]   # runs of 3, 2 and 4 hot days
    stats = climate_statistics(days_of_weather(t_max, [0.0] * 12), heat_threshold_c=40.0)["annual"]
    assert stats["heat_waves"] == 2                          # the 2-day run is not a heat wave
    assert stats["heat_wave_days"] == 7
    assert stats["longest_heat_wave_days"] == 4
    assert stats["hottest_hour_c"] == 41


def test_wet_days_and_dry_spells_use_one_millimetre_per_day():
    rain = [0.0, 2.0, 0.5, 0.0, 0.0, 1.0, 0.0]               # wet: day 2 and day 6 (0.5 mm is not wet)
    stats = climate_statistics(days_of_weather([30] * 7, rain), heat_threshold_c=40.0)
    assert stats["annual"]["wet_days"] == 2
    assert stats["annual"]["longest_dry_spell_days"] == 3      # days 3-5
    assert stats["annual"]["rain_mm"] == pytest.approx(3.5)
    assert stats["monthly"].loc[7, "wet_days"] == 2


def test_daily_summary_uses_houston_days():
    table = days_of_weather([35, 36], [0.0, 0.0])
    summary = daily_summary(table)
    assert list(summary.index.strftime("%Y-%m-%d")) == ["2023-07-01", "2023-07-02"]
    assert summary["t_max"].tolist() == [35, 36]


def test_the_heat_threshold_refuses_2024():
    with pytest.raises(ValueError):
        heat_threshold(days_of_weather([30] * 3, [0.0] * 3, first="2024-07-01"))


def test_the_real_year_is_inside_when_it_sits_between_the_5th_and_95th_percentiles():
    real = {"annual": {"rain_mm": 50.0, "wet_days": 99.0}}
    generated = [{"annual": {"rain_mm": float(v), "wet_days": 10.0}} for v in range(0, 101)]
    table = annual_comparison(real, generated)
    assert bool(table.loc["rain_mm", "inside"]) and not bool(table.loc["wet_days", "inside"])
    assert table.loc["rain_mm", "median"] == 50.0
