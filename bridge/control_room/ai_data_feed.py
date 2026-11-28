"""The brain's data in the app: what its meters and its weather service hand it.

The brain reads four things (smart_grid_ai.control_algorithm.control_algorithm.load_brain_files):
    log       the hourly meter log: observed weather, total demand, rooftop
              solar, nuclear_needed (the forecaster's history)
    forecast  the day-ahead weather forecasts (issued at 00:00 Houston)
    areas     the hourly breaker meters (for each area's NORMAL level: locating faults)
    model     its saved forecaster (Algorithm 1)

REPLAY: exactly smart_grid_ai/data_for_the_ai/ (bridge/export_meter_log.py wrote it from the
        same recorded hours the app replays).
LIVE:   there is no file for today, so the WORLD builds the same tables from
        the generated year: the hours before now become the meter log and the
        area meters (as the city's meters would have read them), and each day's
        forecast is that day's generated weather + the SAME forecast errors as the
        meter log's (weather_forecast_service, dream_city/settings/city.yaml weather_forecast:). The brain
        still only sees meters and forecasts, never the weather to come.

World side (it reads the engine); it hands the brain plain tables.
"""

from __future__ import annotations

import pandas as pd

HOUR = pd.Timedelta(hours=1)
FACILITIES = ("hospital", "police", "school", "town_hall", "mall")
OBSERVED = ("temp_c", "humidity_pct", "cloud_pct", "precip_mm", "wind_m_s", "solar_w_m2")
LIVE_HISTORY_DAYS = 8          # ASSUMPTION: the forecaster needs 7 days (168 h) + the day being planned;
                               # 8 days also give each area a week of "normal" levels. WHY not 28 days
                               # like the replay's normals: each generated hour costs ~45 ms to compute


def replay_data(config: dict) -> dict:
    """REPLAY: the brain's own files, smart_grid_ai/data_for_the_ai/ (and its saved forecaster)."""
    from smart_grid_ai.control_algorithm.control_algorithm import load_brain_files
    return load_brain_files(config)


def meters_for_hour(state) -> tuple[dict, dict]:
    """One engine hour as (main meters, area meters), kW: the same rule as
    bridge/export_meter_log.py (an area meter shows the NET flow through its breaker)."""
    main = {"total_demand_kw": float(state.total_demand_kw), "rooftop_solar_kw": float(state.rooftop_solar_kw)}
    areas = {tile: float(kw) for tile, kw in state.tiles["net_kw"].items()}
    areas.update({name: float(state.facilities_kw[name]) for name in FACILITIES})
    areas["data_center"] = float(state.data_center_kw)
    return main, areas


class LiveFeed:
    """LIVE: the brain's tables, built from the generated year and kept up to date.

    engine    a VirtualCityEngine in generate mode
    config    smart_grid_ai/settings/brain.yaml (for the time zone)
    busy      busy(message): called before a slow build, so the app can say "please wait"
    """

    def __init__(self, engine, config: dict, busy=None):
        from smart_grid_ai.nuclear_forecaster.nuclear_forecaster import load_forecaster
        from dream_city.weather.weather_forecast_service import ForecastSettings

        self.engine = engine
        self.zone = config["site"]["timezone"]
        self.settings = ForecastSettings.from_config()
        self.busy = busy or (lambda message: None)
        self.model = load_forecaster()
        self.log = pd.DataFrame()
        self.areas = pd.DataFrame()
        self.forecast = pd.DataFrame()
        self.days_forecast = set()

    @property
    def data(self) -> dict:
        return {"log": self.log, "forecast": self.forecast, "areas": self.areas, "model": self.model}

    def _midnight(self, t) -> pd.Timestamp:
        return pd.Timestamp(t).tz_convert(self.zone).normalize().tz_convert("UTC")

    def update(self, now_utc) -> dict:
        """Every hour before `now` in the log and area meters (only new ones are
        computed), and the forecasts for today and tomorrow. Returns the data."""
        now = pd.Timestamp(now_utc).floor("h")
        first = self._midnight(now - pd.Timedelta(days=LIVE_HISTORY_DAYS))
        have = self.log.index[-1] + HOUR if len(self.log) else first
        if len(self.log) and (have < first or now < self.log.index[0]):
            self.log, self.areas = pd.DataFrame(), pd.DataFrame()           # jumped: start over
            have = first
        hours = pd.date_range(max(have, first), now, freq="h", inclusive="left")
        if len(hours):
            if len(hours) > 24:
                self.busy(f"Building the brain's meter history for LIVE ({len(hours)} hours)...")
            main_rows, area_rows = [], []
            for hour in hours:
                state = self.engine.state_at(hour)
                main, areas = meters_for_hour(state)
                main.update({name: float(state.weather[name]) for name in OBSERVED})
                main_rows.append(main)
                area_rows.append(areas)
            index = pd.DatetimeIndex(hours, name="hour_utc")
            log = pd.DataFrame(main_rows, index=index)
            log["nuclear_needed_kw"] = log["total_demand_kw"] - log["rooftop_solar_kw"]
            self.log = pd.concat([self.log, log[list(OBSERVED) + ["total_demand_kw", "rooftop_solar_kw",
                                                                   "nuclear_needed_kw"]]])
            self.areas = pd.concat([self.areas, pd.DataFrame(area_rows, index=index)])
            keep = self.log.index >= first
            self.log, self.areas = self.log[keep], self.areas[self.areas.index >= first]
        for day in (self._midnight(now), self._midnight(now + pd.Timedelta(days=1))):
            if day not in self.days_forecast:
                self._add_forecast(day)
        return self.data

    def _add_forecast(self, issue_utc: pd.Timestamp):
        """The weather service's forecast issued at this midnight: the generated weather of
        its 24 hours + the meter log's own forecast errors (same seed rule)."""
        from dream_city.city_engine import clear_sky_hourly
        from dream_city.weather.weather_forecast_service import day_ahead_forecasts

        hours = pd.date_range(issue_utc, periods=self.settings.hours_ahead, freq="h")
        generator = self.engine.generator
        # WHY by year: a forecast issued on 31 Dec runs into next year's generated weather.
        years = sorted({generator.year_of(h) for h in hours})
        observed = pd.concat([generator.year(y) for y in years]).reindex(hours)
        local_day = issue_utc.tz_convert(self.zone).date()
        table = day_ahead_forecasts(observed[list(OBSERVED)], clear_sky_hourly(self.engine.site, hours), self.settings,
                                    self.zone, first_day=local_day, last_day=local_day)
        table = table.drop(columns=["issue_local", "target_local"], errors="ignore")
        self.forecast = pd.concat([self.forecast, table], ignore_index=True)
        self.days_forecast.add(issue_utc)
