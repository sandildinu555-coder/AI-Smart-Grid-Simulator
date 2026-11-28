"""Offline tests for dream_city/data_to_train_the_city/build_dataset.py. Nothing here downloads anything:
each test builds a tiny input by hand, so a failure points at one rule."""

import numpy as np
import pandas as pd
import pytest

from dream_city.data_to_train_the_city.build_dataset import (
    INTERVALS, WEATHER_COLUMNS, count_gaps, ercot_rows_to_utc, fill_short_gaps,
    fill_weather_gaps, missing_runs, parse_nasa, scale_facilities, scale_houses, to_hourly_kw,
)

TZ = "America/Chicago"


def ercot_row(date, n_values, profile="RESLOWR", kwh=1.0):
    """One ERCOT workbook row: `n_values` filled quarter-hours, the rest blank."""
    row = {"profile": profile, "date": date}
    row.update({name: (kwh if k < n_values else np.nan) for k, name in enumerate(INTERVALS)})
    return row


def every_step_is(index, minutes):
    return bool((index.to_series().diff().dropna() == pd.Timedelta(minutes=minutes)).all())


def hourly(values):
    start = pd.Timestamp("2022-01-01", tz="UTC")
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="h"), dtype=float)


# ---------------------------------------------------------------- daylight saving

def test_normal_day_starts_at_local_midnight_in_utc():
    # 15 Jan 2024 is Central Standard Time (UTC-6): local midnight is 06:00 UTC.
    quarter_hours, days = ercot_rows_to_utc(pd.DataFrame([ercot_row("2024-01-15", 96)]), TZ)
    assert len(quarter_hours) == 96
    assert quarter_hours.index[0] == pd.Timestamp("2024-01-15 06:00", tz="UTC")
    assert quarter_hours.index[-1] == pd.Timestamp("2024-01-16 05:45", tz="UTC")
    assert days["quarter_hours"].tolist() == [96]


def test_spring_forward_day_has_92_quarter_hours_and_no_hole():
    # 10 Mar 2024: clocks jump 02:00 -> 03:00. Midnight is CST (06:00 UTC),
    # the next midnight is CDT (05:00 UTC): 23 real hours.
    quarter_hours, _ = ercot_rows_to_utc(pd.DataFrame([ercot_row("2024-03-10", 92)]), TZ)
    assert len(quarter_hours) == 92
    assert quarter_hours.index[0] == pd.Timestamp("2024-03-10 06:00", tz="UTC")
    assert quarter_hours.index[-1] == pd.Timestamp("2024-03-11 04:45", tz="UTC")
    assert every_step_is(quarter_hours.index, 15)


def test_fall_back_day_has_100_quarter_hours_and_no_repeat():
    # 3 Nov 2024: 01:00-02:00 happens twice. Midnight is CDT (05:00 UTC),
    # the next midnight is CST (06:00 UTC): 25 real hours.
    quarter_hours, _ = ercot_rows_to_utc(pd.DataFrame([ercot_row("2024-11-03", 100)]), TZ)
    assert len(quarter_hours) == 100
    assert quarter_hours.index.is_unique
    assert quarter_hours.index[0] == pd.Timestamp("2024-11-03 05:00", tz="UTC")
    assert quarter_hours.index[-1] == pd.Timestamp("2024-11-04 05:45", tz="UTC")


def test_days_around_a_clock_change_join_without_gap_or_overlap():
    rows = pd.DataFrame([ercot_row(day, n) for day, n in
                         [("2024-03-09", 96), ("2024-03-10", 92), ("2024-03-11", 96)]])
    quarter_hours, _ = ercot_rows_to_utc(rows, TZ)
    assert len(quarter_hours) == 96 + 92 + 96
    assert every_step_is(quarter_hours.index, 15)


def test_a_value_after_the_end_of_a_short_day_is_rejected():
    # A 93rd value on the spring-forward day would mean we misread ERCOT's layout.
    with pytest.raises(ValueError, match="after the end of the day"):
        ercot_rows_to_utc(pd.DataFrame([ercot_row("2024-03-10", 93)]), TZ)


# ---------------------------------------------------------------- units

def test_hourly_kw_is_the_sum_of_four_quarter_hour_kwh():
    index = pd.date_range(pd.Timestamp("2024-01-15 06:00", tz="UTC"), periods=8, freq="15min")
    quarter_hours = pd.DataFrame({"RESLOWR": [0.5] * 4 + [0.25] * 4}, index=index)
    hourly_kw = to_hourly_kw(quarter_hours)
    # 4 x 0.5 kWh = 2 kWh used in one hour = 2 kW on average (not 0.5).
    assert hourly_kw["RESLOWR"].tolist() == [2.0, 1.0]
    assert hourly_kw.index[0] == index[0]          # labelled by the START of the hour


NASA_UNITS = {"T2M": "C", "RH2M": "%", "PRECTOTCORR": "mm/hour", "CLOUD_AMT": "%",
              "ALLSKY_SFC_SW_DWN": "Wh/m^2", "WS10M": "m/s"}


def nasa_payload(units=NASA_UNITS):
    hours = ["2022010100", "2022010101", "2022010102"]
    return {
        "header": {"fill_value": -999.0, "time_standard": "UTC"},
        "parameters": {name: {"units": unit} for name, unit in units.items()},
        "properties": {"parameter": {name: dict(zip(hours, [1.0, -999.0, 3.0])) for name in units}},
    }


def test_parse_nasa_renames_columns_and_marks_fill_values_missing():
    table = parse_nasa(nasa_payload())
    assert list(table.columns) == WEATHER_COLUMNS
    assert table.index[0] == pd.Timestamp("2022-01-01 00:00", tz="UTC")
    assert table["temp_c"].isna().tolist() == [False, True, False]   # -999 is "no data", not -999 degrees


def test_parse_nasa_refuses_units_it_does_not_expect():
    units = dict(NASA_UNITS, ALLSKY_SFC_SW_DWN="MJ/m^2/day")
    with pytest.raises(ValueError, match="ALLSKY_SFC_SW_DWN"):
        parse_nasa(nasa_payload(units))


# ---------------------------------------------------------------- gaps

def test_missing_runs_measures_each_hole():
    values = hourly([1, None, None, 4, None, 6])
    runs = missing_runs(values.isna())
    assert runs.tolist() == [2, 1]
    assert runs.index[0] == values.index[1]


def test_a_short_hole_is_filled_with_a_straight_line():
    filled, count = fill_short_gaps(hourly([10, None, None, 40]), max_run=6, what="test")
    assert filled.tolist() == [10, 20, 30, 40]
    assert count == 2


def test_a_long_hole_stops_the_build():
    with pytest.raises(ValueError, match="7 values missing in a row"):
        count_gaps(hourly([1] + [None] * 7 + [9]), max_run=6, what="test")


def test_a_hole_at_the_edge_stops_the_build():
    with pytest.raises(ValueError, match="start or end"):
        count_gaps(hourly([None, 2, 3]), max_run=6, what="test")


def weather_with_solar(solar):
    weather = pd.DataFrame({column: hourly([1.0] * len(solar)) for column in WEATHER_COLUMNS})
    weather["solar_w_m2"] = hourly(solar)
    return weather


def test_a_daytime_sun_hole_follows_the_clear_sky_shape():
    clear_sky = hourly([0, 100, 400, 500, 300])
    weather = weather_with_solar([0, 50, None, 250, 150])        # half of clear sky, one hole
    filled, report = fill_weather_gaps(weather, clear_sky)
    # Clear-sky index 0.5 either side -> 0.5 x 400 = 200. A straight line in W/m2 would give 150.
    assert filled["solar_w_m2"].iloc[2] == pytest.approx(200)
    assert report["solar_w_m2"][0] == 1


def test_a_sun_hole_at_night_becomes_zero():
    clear_sky = hourly([0, 0, 0, 100])
    filled, _ = fill_weather_gaps(weather_with_solar([0, None, 0, 50]), clear_sky)
    assert filled["solar_w_m2"].iloc[1] == 0


# ---------------------------------------------------------------- scaling

def every_hour(series):
    return pd.Series(True, index=series.index)


def test_houses_take_the_blend_shape_and_the_configured_level():
    profiles = pd.DataFrame({"RESLOWR": hourly([1.0, 2.0]), "RESHIWR": hourly([3.0, 4.0])})
    # Blend = 0.75 x RESLOWR + 0.25 x RESHIWR = [1.5, 2.5] kW (average 2 kW).
    # 8,760 kWh a year is an average of 1 kW, so each house is the blend / 2.
    kw = scale_houses(profiles, 2000, {"RESLOWR": 0.75, "RESHIWR": 0.25}, kwh_per_house_year=8760,
                      fit=every_hour(profiles))
    assert kw.tolist() == pytest.approx([2000 * 0.75, 2000 * 1.25])
    assert kw.mean() / 2000 * 8760 == pytest.approx(8760)


def test_a_facility_keeps_its_shape_and_averages_its_cbecs_target():
    shape = hourly([1.0, 2.0, 3.0, 2.0])
    hospital = {"id": "hospital", "area_ft2": 100_000, "kwh_per_ft2_year": 28.8, "ercot_profile": "BUSHILF"}
    kw = scale_facilities(pd.DataFrame({"BUSHILF": shape}), [hospital], fit=every_hour(shape))["hospital"]
    assert kw.mean() == pytest.approx(100_000 * 28.8 / 8760)     # 328.8 kW
    assert np.allclose(kw / shape, kw.iloc[0] / shape.iloc[0])   # one constant multiplier


def test_test_hours_cannot_change_the_scale():
    # Leakage guard: the constant may only look at the fit (training) hours.
    # Make the "test" hours absurdly large; the training hours must not move.
    fit = pd.Series([True, True, False, False], index=hourly([0, 0, 0, 0]).index)
    normal = pd.DataFrame({"RESLOWR": hourly([1.0, 3.0, 2.0, 2.0])})
    extreme = pd.DataFrame({"RESLOWR": hourly([1.0, 3.0, 500.0, 900.0])})
    scale = dict(n_houses=1, weights={"RESLOWR": 1.0}, kwh_per_house_year=8760, fit=fit)
    a = scale_houses(normal, **scale)
    b = scale_houses(extreme, **scale)
    assert a[fit].tolist() == pytest.approx(b[fit].tolist())      # training rows identical
    assert a[fit].mean() == pytest.approx(1.0)                     # 8,760 kWh/yr = 1 kW on the fit hours
