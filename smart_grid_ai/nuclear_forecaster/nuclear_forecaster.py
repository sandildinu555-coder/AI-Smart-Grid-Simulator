"""Algorithm 1: forecast tomorrow's nuclear need (the grid brain).

THE QUESTION
Every day at 00:00 Houston time the brain decides how much power to ask the
nuclear plant for over the next 24 hours. For t = 00:00, 01:00, ... 23:00 it needs

    nuclear_needed_kw(t) = total_demand_kw(t) - rooftop_solar_kw(t)

THE RULES: only what a real utility has at midnight
  - the last 168 hours of its meter log (total demand, rooftop solar,
    nuclear_needed, observed weather), all from BEFORE the issue time;
  - the day-ahead weather FORECAST for those 24 hours. Never the weather that
    will really happen: that would be cheating;
  - the calendar: hour, weekday, US federal holiday, season.
It never reads the area meters (they are only for locating faults) and
never anything inside the city.

THE TRAP
The data center grows every New Year (10 MW of servers in 2022, 15 MW in
2023, 20 MW in 2024), hidden inside total demand. So 2024's level was never
seen in training. A model that predicts the LEVEL can only give back levels
like the ones it learned from. A model that predicts the CHANGE vs the same
hour last week only needs last week's level, which has the new data center
in it from the 8th of January on.

THE CONTESTANTS (smart_grid_ai/nuclear_forecaster/train_nuclear_forecaster.py runs the contest)
  seasonal_naive                     the same hour last week; no learning
  boosting_level, boosting_change    gradient-boosted trees on lag features
  mlp_level, mlp_change              a small neural net on the same features
  lstm_level, lstm_change            seq2seq: an encoder reads the 168 h, a decoder writes the 24 h

Brain side: imports nothing from the city.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from smart_grid_ai.ai_data_loader import HOUR, SEASONS, WEATHER, as_utc, calendar, local_date
from smart_grid_ai.folders import TRAINED_MODEL

NEED = "nuclear_needed_kw"
HISTORY_SERIES = (NEED, "total_demand_kw", "rooftop_solar_kw") + WEATHER
MODEL_NAME = "nuclear_forecast"          # smart_grid_ai/nuclear_forecaster/trained_model/nuclear_forecast.pt (or .joblib) + .json
ONE_HOUR = np.timedelta64(1, "h")


def naive_utc(times) -> np.ndarray:
    """Moments as plain numpy datetime64 in UTC (no zone attached): fast to add hours to."""
    return as_utc(times).tz_localize(None).to_numpy()


# ═══════════════════════════════════════════════════════════════════════════
# STEP 1 — THE SAMPLES: one per forecast the brain could have made
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class Samples:
    """Every forecast the brain could make, as aligned arrays (N forecasts).

    issue_utc   (N,)            the issue moments (local midnights, as UTC)
    target_utc  (N, H)          the hours being forecast (H = 24): numpy datetime64, UTC
    history     name -> (N, L)  the meter log's last L = 168 hours, oldest first;
                                column L-1 is the hour just BEFORE the issue
    forecast    name -> (N, H)  the weather forecast for the target hours
    actual      (N, H)          nuclear_needed_kw that really happened
                                (NaN where it hasn't happened yet)
    """
    issue_utc: pd.DatetimeIndex
    target_utc: np.ndarray
    history: dict
    forecast: dict
    actual: np.ndarray

    def __len__(self):
        return len(self.issue_utc)

    @property
    def horizon(self) -> int:
        return self.target_utc.shape[1]

    @property
    def lookback(self) -> int:
        return next(iter(self.history.values())).shape[1]

    def lag(self, name: str, hours: int) -> np.ndarray:
        """`name`'s value `hours` before each target hour, shape (N, H).

        Target h is the moment issue + h, so `hours` earlier is history column
        L - hours + h. WHY hours >= H: then even the last target (h = H-1)
        reaches back to before the issue. Nothing from after midnight can
        leak in, by construction: the lag only ever reads the history window.
        """
        if not self.horizon <= hours <= self.lookback:
            raise ValueError(f"a lag must be between {self.horizon} and {self.lookback} hours, got {hours}")
        start = self.lookback - hours
        return self.history[name][:, start:start + self.horizon]

    def select(self, mask) -> "Samples":
        """The samples where `mask` is True (same arrays, fewer rows)."""
        mask = np.asarray(mask, dtype=bool)
        return Samples(self.issue_utc[mask], self.target_utc[mask],
                       {k: v[mask] for k, v in self.history.items()},
                       {k: v[mask] for k, v in self.forecast.items()}, self.actual[mask])


def build_samples(log: pd.DataFrame, forecast: pd.DataFrame, lookback: int = 168, horizon: int = 24,
                  issues=None) -> Samples:
    """One sample per issue time that has a whole forecast and `lookback` hours of log before it.

    log       the meter log, indexed by UTC hour (one row per hour)
    forecast  the weather forecasts: issue_time_utc, target_time_utc, lead_h + weather
    issues    which issue times to build (default: every issue that fits)
    """
    fc = forecast.sort_values(["issue_time_utc", "lead_h"], kind="stable")
    counts = fc.groupby("issue_time_utc").size()
    whole = pd.DatetimeIndex(counts.index[counts.to_numpy() == horizon])
    if issues is None:
        issues = whole
    else:
        issues = as_utc(issues).unique().sort_values()
        if not issues.isin(whole).all():
            raise ValueError(f"no whole {horizon} h forecast for {list(issues[~issues.isin(whole)])}")

    # Each issue's row number in the log: the hour AT the issue (= the first target).
    # Keep an issue only if the whole week before it is in the log. The target
    # hours may run past the end of the log (the planner forecasts the future).
    position = np.asarray((issues - log.index[0]) / HOUR, dtype=float)
    usable = (position >= lookback) & (position <= len(log)) & (position == np.round(position))
    issues, position = issues[usable], position[usable].astype(int)
    if len(issues) == 0:
        raise ValueError(f"no issue time has {lookback} hours of meter log before it")

    past = position[:, None] + np.arange(-lookback, 0)                 # (N, L): strictly before the issue
    history = {name: log[name].to_numpy(dtype=float)[past] for name in HISTORY_SERIES}
    ahead = position[:, None] + np.arange(horizon)                     # (N, H): the target hours
    need = log[NEED].to_numpy(dtype=float)
    actual = np.full(ahead.shape, np.nan)
    known = ahead < len(log)
    actual[known] = need[ahead[known]]
    target_utc = naive_utc(issues)[:, None] + np.arange(horizon) * ONE_HOUR

    rows = fc[fc["issue_time_utc"].isin(issues)]
    weather = {name: rows[name].to_numpy(dtype=float).reshape(len(issues), horizon) for name in WEATHER}
    stamped = naive_utc(rows["target_time_utc"]).reshape(len(issues), horizon)
    if not (stamped == target_utc).all():
        raise ValueError("the forecast's target hours don't line up with the meter log's hours")
    return Samples(issues, target_utc, history, weather, actual)


def split_samples(samples: Samples, split: dict, zone: str) -> dict:
    """{'train': ..., 'validation': ..., 'test': ...} by each issue's local date
    (smart_grid_ai/settings/brain.yaml nuclear_forecast.split). WHY by date, never shuffled:
    the brain forecasts the future from the past, so its test must too."""
    dates = local_date(samples.issue_utc, zone)
    return {part: samples.select((dates >= first) & (dates <= last)) for part, (first, last) in split.items()}


# ═══════════════════════════════════════════════════════════════════════════
# STEP 2 — THE FEATURES: what is known at midnight (boosting and the MLP)
# ═══════════════════════════════════════════════════════════════════════════

def degree_hours(temp_c, heating_below: float, cooling_above: float):
    """(heating, cooling) degrees: how far below 18 C / above 24 C. Demand
    grows with these (a hockey stick), not with the temperature itself."""
    temp = np.asarray(temp_c, dtype=float)
    return np.maximum(heating_below - temp, 0.0), np.maximum(temp - cooling_above, 0.0)


def tabular_features(s: Samples, zone: str, comfort=(18.0, 24.0)) -> pd.DataFrame:
    """One row per (forecast, target hour): N x H rows, every column known at the issue time.

    calendar of the target hour   hour, weekday, weekend, holiday, day of year (circles)
    the weather forecast          the 6 forecast values + heating and cooling degrees
    the meter log (lags)          need, demand and solar 24 h and 168 h before the
                                  target hour; the last hour before midnight; the
                                  last day's and week's mean need
    the observed weather (lags)   temperature and sunlight 24 h and 168 h before
    change vs last week           forecast minus last week's observed weather,
                                  so a model can explain "why will it differ from last week?"
    """
    n, h = len(s), s.horizon
    target = s.target_utc.ravel()
    cal = calendar(target, zone)
    last_week = calendar(target - 168 * ONE_HOUR, zone)

    def per_forecast(values):            # one number per forecast -> repeated for its H hours
        return np.repeat(values, h)

    heat, cool = degree_hours(s.forecast["temp_c"], *comfort)
    heat_168, cool_168 = degree_hours(s.lag("temp_c", 168), *comfort)
    f = {"lead_h": np.tile(np.arange(h), n)}
    for column in ("hour", "weekday", "is_weekend", "is_holiday", "hour_sin", "hour_cos", "doy_sin", "doy_cos"):
        f[column] = cal[column].to_numpy(dtype=float)
    f["holiday_lag168"] = last_week["is_holiday"].to_numpy(dtype=float)
    for name in WEATHER:
        f[f"fc_{name}"] = s.forecast[name].ravel()
    f["fc_heating"], f["fc_cooling"] = heat.ravel(), cool.ravel()
    f["need_lag24"], f["need_lag168"] = s.lag(NEED, 24).ravel(), s.lag(NEED, 168).ravel()
    f["need_last"] = per_forecast(s.history[NEED][:, -1])
    f["need_mean24"] = per_forecast(s.history[NEED][:, -24:].mean(axis=1))
    f["need_mean168"] = per_forecast(s.history[NEED].mean(axis=1))
    f["demand_lag24"], f["demand_lag168"] = s.lag("total_demand_kw", 24).ravel(), s.lag("total_demand_kw", 168).ravel()
    f["solar_lag24"], f["solar_lag168"] = s.lag("rooftop_solar_kw", 24).ravel(), s.lag("rooftop_solar_kw", 168).ravel()
    f["temp_lag24"], f["temp_lag168"] = s.lag("temp_c", 24).ravel(), s.lag("temp_c", 168).ravel()
    f["sun_lag24"], f["sun_lag168"] = s.lag("solar_w_m2", 24).ravel(), s.lag("solar_w_m2", 168).ravel()
    f["d_temp_168"] = f["fc_temp_c"] - f["temp_lag168"]
    f["d_sun_168"] = f["fc_solar_w_m2"] - f["sun_lag168"]
    f["d_heating_168"] = f["fc_heating"] - heat_168.ravel()
    f["d_cooling_168"] = f["fc_cooling"] - cool_168.ravel()
    return pd.DataFrame(f)


def target_values(s: Samples, target: str) -> np.ndarray:
    """What a model learns to predict, (N, H): the level itself, or the change
    vs the same hour last week."""
    if target == "level":
        return s.actual
    if target == "change":
        return s.actual - s.lag(NEED, 168)
    raise ValueError(f"target must be 'level' or 'change', got {target!r}")


def to_level(s: Samples, target: str, values: np.ndarray) -> np.ndarray:
    """A model's output back to nuclear_needed_kw: a change is added to last week's value."""
    values = np.asarray(values, dtype=float).reshape(len(s), s.horizon)
    return values + s.lag(NEED, 168) if target == "change" else values


# ═══════════════════════════════════════════════════════════════════════════
# STEP 3 — THE SEQUENCES: the same knowledge, hour by hour (for the LSTM)
# ═══════════════════════════════════════════════════════════════════════════

ENCODER_CALENDAR = ("hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "is_holiday")
DECODER_CALENDAR = ("hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "is_holiday", "doy_sin", "doy_cos")


def sequences(s: Samples, zone: str, comfort=(18.0, 24.0)) -> tuple[np.ndarray, np.ndarray]:
    """(encoder input (N, L, Fe), decoder input (N, H, Fd)).

    Encoder, one step per past hour: the meter log (need, demand, solar, the 6
    observed weather values) + the calendar of that hour.
    Decoder, one step per target hour: the forecast weather + heating/cooling
    degrees + the calendar + the same lags the tabular models get (need 24 h
    and 168 h before, last week's temperature and sunlight). WHY give the
    decoder the lags too: the LSTM must not lose the contest just for
    knowing less than the trees.
    """
    n, lookback, h = len(s), s.lookback, s.horizon
    past_times = naive_utc(s.issue_utc)[:, None] - np.arange(lookback, 0, -1) * ONE_HOUR
    past_cal = calendar(past_times.ravel(), zone)
    encoder = [s.history[name] for name in HISTORY_SERIES]
    encoder += [past_cal[c].to_numpy(dtype=float).reshape(n, lookback) for c in ENCODER_CALENDAR]

    cal = calendar(s.target_utc.ravel(), zone)
    heat, cool = degree_hours(s.forecast["temp_c"], *comfort)
    decoder = [s.forecast[name] for name in WEATHER] + [heat, cool]
    decoder += [cal[c].to_numpy(dtype=float).reshape(n, h) for c in DECODER_CALENDAR]
    decoder += [s.lag(NEED, 24), s.lag(NEED, 168), s.lag("temp_c", 168), s.lag("solar_w_m2", 168)]
    return np.stack(encoder, axis=-1), np.stack(decoder, axis=-1)


# ═══════════════════════════════════════════════════════════════════════════
# STEP 4 — CONTESTANT A: seasonal naive ("the same hour last week")
# ═══════════════════════════════════════════════════════════════════════════

class SeasonalNaive:
    """The baseline every model must beat: tomorrow at 17:00 = last week at 17:00.

    WHY last week and not yesterday: a Monday looks like last Monday, not like
    Sunday. It learns nothing, so it can't overfit, and it follows the data
    center's New Year step one week late, all by itself.
    """
    name, family, target = "seasonal_naive", "naive", "level"

    def fit(self, train: Samples, validation: Samples):
        return self

    def predict(self, s: Samples) -> np.ndarray:
        return s.lag(NEED, 168).copy()


# ═══════════════════════════════════════════════════════════════════════════
# STEP 5 — CONTESTANT B: gradient boosting on the features
# ═══════════════════════════════════════════════════════════════════════════

class BoostedForecaster:
    """Gradient-boosted trees (scikit-learn HistGradientBoostingRegressor).

    One model for all 24 target hours, with lead_h as a feature. Early stopping
    watches the validation months: training stops when n_iter_no_change new
    trees haven't improved the validation loss. WHY trees fail the trap: a tree
    predicts the average of training rows in a leaf, so it can never predict
    a level above the highest it saw. Predicting the change avoids that.
    """
    family = "boosting"

    def __init__(self, target: str, settings: dict, zone: str, comfort=(18.0, 24.0), seed: int = 0):
        self.target, self.settings, self.zone, self.comfort, self.seed = target, dict(settings), zone, comfort, seed
        self.name = f"boosting_{target}"
        self.model = None
        self.columns = None

    def _xy(self, s: Samples):
        x = tabular_features(s, self.zone, self.comfort)
        y = target_values(s, self.target).ravel()
        keep = ~np.isnan(y)
        return x[keep], y[keep]

    def fit(self, train: Samples, validation: Samples):
        from sklearn.ensemble import HistGradientBoostingRegressor

        x, y = self._xy(train)
        x_val, y_val = self._xy(validation)
        self.columns = list(x.columns)
        p = self.settings
        self.model = HistGradientBoostingRegressor(
            learning_rate=p["learning_rate"], max_iter=p["max_iter"], max_leaf_nodes=p["max_leaf_nodes"],
            min_samples_leaf=p["min_samples_leaf"], l2_regularization=p["l2_regularization"],
            early_stopping=True, n_iter_no_change=p["n_iter_no_change"], random_state=self.seed)
        # WHY X_val/y_val: the stopping point is chosen on the validation MONTHS
        # (Nov-Dec 2023), not on a random slice of training rows (that would
        # mix the future into the past).
        self.model.fit(x, y, X_val=x_val, y_val=y_val)
        self.info = {"trees": int(self.model.n_iter_)}
        return self

    def predict(self, s: Samples) -> np.ndarray:
        x = tabular_features(s, self.zone, self.comfort)[self.columns]
        return to_level(s, self.target, self.model.predict(x))


# ═══════════════════════════════════════════════════════════════════════════
# STEP 6 — CONTESTANT C: a small neural net (MLP) on the same features
# ═══════════════════════════════════════════════════════════════════════════

class Scaler:
    """Standardise with the TRAINING rows' mean and spread: (x - mean) / sd.
    WHY training rows only: the validation and test sets must not shape the model."""

    def __init__(self, mean, sd):
        self.mean = np.asarray(mean, dtype=float)
        self.sd = np.asarray(sd, dtype=float)

    @classmethod
    def fit(cls, values: np.ndarray, axis=0):
        sd = np.nanstd(values, axis=axis)
        return cls(np.nanmean(values, axis=axis), np.where(sd > 1e-9, sd, 1.0))   # a constant column stays as is

    def __call__(self, values):
        return (np.asarray(values, dtype=float) - self.mean) / self.sd

    def back(self, values):
        return np.asarray(values, dtype=float) * self.sd + self.mean

    def as_lists(self):
        return {"mean": np.atleast_1d(self.mean).tolist(), "sd": np.atleast_1d(self.sd).tolist()}


def train_network(net, inputs, y, val_inputs, val_actual_kw, decode, settings: dict, seed: int) -> dict:
    """Train a PyTorch net with early stopping on the validation MAE in kW.

    Adam on the mean squared error of the SCALED target, mini-batches in a
    seeded random order. After every epoch: predict the validation months,
    decode to kW and measure the MAE. Keep the best epoch's weights; stop
    after `patience` epochs with no improvement.
    """
    import torch

    torch.manual_seed(seed)
    order_rng = torch.Generator().manual_seed(seed)
    optimiser = torch.optim.Adam(net.parameters(), lr=settings["learning_rate"],
                                 weight_decay=settings["weight_decay"])
    best_mae, best_state, best_epoch, curve = np.inf, None, -1, []
    n = len(y)
    for epoch in range(settings["max_epochs"]):
        net.train()
        order = torch.randperm(n, generator=order_rng)
        for start in range(0, n, settings["batch_size"]):
            batch = order[start:start + settings["batch_size"]]
            loss = torch.nn.functional.mse_loss(net(*[x[batch] for x in inputs]), y[batch])
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)   # WHY: keeps an LSTM from a sudden huge step
            optimiser.step()
        net.eval()
        with torch.no_grad():
            predicted = net(*val_inputs).numpy()
        mae = float(np.nanmean(np.abs(decode(predicted) - val_actual_kw)))
        curve.append(mae)
        if mae < best_mae:
            best_mae, best_state, best_epoch = mae, copy.deepcopy(net.state_dict()), epoch
        elif epoch - best_epoch >= settings["patience"]:
            break
    net.load_state_dict(best_state)
    net.eval()
    return {"best_epoch": best_epoch + 1, "epochs_run": len(curve), "validation_mae_kw": best_mae, "curve": curve}


class MLPForecaster:
    """A small fully connected net on the tabular features (PyTorch).

    Inputs standardised with the training rows; the target (level or change)
    standardised too, so every number the net sees is around 0 +- 1.
    WHY an MLP after the trees: it can extrapolate a little (its output is a
    weighted sum, not a leaf average), so it may handle the new level better
    than boosting even when predicting the level.
    """
    family = "mlp"

    def __init__(self, target: str, settings: dict, zone: str, comfort=(18.0, 24.0), seed: int = 0):
        self.target, self.settings, self.zone, self.comfort, self.seed = target, dict(settings), zone, comfort, seed
        self.name = f"mlp_{target}"
        self.net = self.columns = self.x_scale = self.y_scale = None

    def _network(self, n_inputs: int):
        import torch.nn as nn
        layers, width = [], n_inputs
        for hidden in self.settings["hidden"]:
            layers += [nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(self.settings["dropout"])]
            width = hidden
        return nn.Sequential(*layers, nn.Linear(width, 1))

    def _inputs(self, s: Samples):
        import torch
        x = tabular_features(s, self.zone, self.comfort)[self.columns].to_numpy(dtype=float)
        return (torch.tensor(self.x_scale(x), dtype=torch.float32),)

    def fit(self, train: Samples, validation: Samples):
        import torch

        x = tabular_features(train, self.zone, self.comfort)
        self.columns = list(x.columns)
        y = target_values(train, self.target).ravel()
        keep = ~np.isnan(y)
        self.x_scale = Scaler.fit(x.to_numpy(dtype=float)[keep])
        self.y_scale = Scaler.fit(y[keep])
        torch.manual_seed(self.seed)               # WHY here: the starting weights are random too
        self.net = self._network(len(self.columns))
        inputs = (self._inputs(train)[0][torch.from_numpy(keep)],)
        target = torch.tensor(self.y_scale(y[keep]), dtype=torch.float32).unsqueeze(1)
        decode = lambda out: to_level(validation, self.target, self.y_scale.back(out.ravel()))
        self.info = train_network(self.net, inputs, target, self._inputs(validation), validation.actual,
                                  decode, self.settings, self.seed)
        return self

    def predict(self, s: Samples) -> np.ndarray:
        import torch
        with torch.no_grad():
            out = self.net(*self._inputs(s)).numpy().ravel()
        return to_level(s, self.target, self.y_scale.back(out))

    def checkpoint(self) -> dict:
        return {"family": self.family, "target": self.target, "settings": self.settings, "zone": self.zone,
                "comfort": list(self.comfort), "seed": self.seed, "columns": self.columns,
                "x_scale": self.x_scale.as_lists(), "y_scale": self.y_scale.as_lists(),
                "state_dict": self.net.state_dict()}

    @classmethod
    def from_checkpoint(cls, c: dict):
        model = cls(c["target"], c["settings"], c["zone"], tuple(c["comfort"]), c["seed"])
        model.columns = c["columns"]
        model.x_scale = Scaler(**c["x_scale"])
        model.y_scale = Scaler(**c["y_scale"])
        model.net = model._network(len(model.columns))
        model.net.load_state_dict(c["state_dict"])
        model.net.eval()
        return model


# ═══════════════════════════════════════════════════════════════════════════
# STEP 7 — CONTESTANT D: the LSTM seq2seq (encoder reads 168 h, decoder writes 24 h)
# ═══════════════════════════════════════════════════════════════════════════

def _seq2seq(n_encoder: int, n_decoder: int, hidden: int, dropout: float):
    """encoder LSTM -> its final memory starts the decoder LSTM -> one number per target hour.

    WHY no feeding back its own predictions: everything the decoder needs at
    hour h (the forecast weather, the calendar, last week's value) is known
    at midnight, so each step reads facts instead of its own guesses, and one
    bad hour can't snowball into the next.
    """
    import torch.nn as nn

    class Seq2Seq(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.LSTM(n_encoder, hidden, batch_first=True)
            self.decoder = nn.LSTM(n_decoder, hidden, batch_first=True)
            self.dropout = nn.Dropout(dropout)
            self.head = nn.Linear(hidden, 1)

        def forward(self, past, future):
            _, memory = self.encoder(past)               # (h, c) after reading the whole week
            out, _ = self.decoder(future, memory)        # 24 steps, starting from that memory
            return self.head(self.dropout(out)).squeeze(-1)

    return Seq2Seq()


class LSTMForecaster:
    """Seq2seq LSTM: reads the last 168 hours, writes the next 24 (PyTorch).

    Every input feature is standardised with the training forecasts; the
    target (level or change) too. Early stopping on the validation MAE.
    """
    family = "lstm"

    def __init__(self, target: str, settings: dict, zone: str, comfort=(18.0, 24.0), seed: int = 0):
        self.target, self.settings, self.zone, self.comfort, self.seed = target, dict(settings), zone, comfort, seed
        self.name = f"lstm_{target}"
        self.net = self.enc_scale = self.dec_scale = self.y_scale = None

    def _inputs(self, s: Samples):
        import torch
        past, future = sequences(s, self.zone, self.comfort)
        return (torch.tensor(self.enc_scale(past), dtype=torch.float32),
                torch.tensor(self.dec_scale(future), dtype=torch.float32))

    def fit(self, train: Samples, validation: Samples):
        import torch

        past, future = sequences(train, self.zone, self.comfort)
        y = target_values(train, self.target)
        keep = ~np.isnan(y).any(axis=1)
        self.enc_scale = Scaler.fit(past[keep].reshape(-1, past.shape[-1]))
        self.dec_scale = Scaler.fit(future[keep].reshape(-1, future.shape[-1]))
        self.y_scale = Scaler.fit(y[keep].ravel())
        self.shape = (past.shape[-1], future.shape[-1])
        torch.manual_seed(self.seed)               # WHY here: the starting weights are random too
        self.net = _seq2seq(*self.shape, self.settings["hidden"], self.settings["dropout"])
        inputs = tuple(x[torch.from_numpy(keep)] for x in self._inputs(train))
        target = torch.tensor(self.y_scale(y[keep]), dtype=torch.float32)
        decode = lambda out: to_level(validation, self.target, self.y_scale.back(out))
        self.info = train_network(self.net, inputs, target, self._inputs(validation), validation.actual,
                                  decode, self.settings, self.seed)
        return self

    def predict(self, s: Samples) -> np.ndarray:
        import torch
        with torch.no_grad():
            out = self.net(*self._inputs(s)).numpy()
        return to_level(s, self.target, self.y_scale.back(out))

    def checkpoint(self) -> dict:
        return {"family": self.family, "target": self.target, "settings": self.settings, "zone": self.zone,
                "comfort": list(self.comfort), "seed": self.seed, "shape": list(self.shape),
                "enc_scale": self.enc_scale.as_lists(), "dec_scale": self.dec_scale.as_lists(),
                "y_scale": self.y_scale.as_lists(), "state_dict": self.net.state_dict()}

    @classmethod
    def from_checkpoint(cls, c: dict):
        model = cls(c["target"], c["settings"], c["zone"], tuple(c["comfort"]), c["seed"])
        model.shape = tuple(c["shape"])
        model.enc_scale, model.dec_scale = Scaler(**c["enc_scale"]), Scaler(**c["dec_scale"])
        model.y_scale = Scaler(**c["y_scale"])
        model.net = _seq2seq(*model.shape, c["settings"]["hidden"], c["settings"]["dropout"])
        model.net.load_state_dict(c["state_dict"])
        model.net.eval()
        return model


def make_contestants(config: dict) -> list:
    """The seven contestants, every setting from smart_grid_ai/settings/brain.yaml (nuclear_forecast:)."""
    nf = config["nuclear_forecast"]
    zone = config["site"]["timezone"]
    comfort = (float(nf["heating_below_c"]), float(nf["cooling_above_c"]))
    seed = int(nf["seed"])
    models = [SeasonalNaive()]
    for kind, settings in ((BoostedForecaster, nf["boosting"]), (MLPForecaster, nf["mlp"]),
                           (LSTMForecaster, nf["lstm"])):
        models += [kind(target, settings, zone, comfort, seed) for target in ("level", "change")]
    return models


# ═══════════════════════════════════════════════════════════════════════════
# STEP 8 — THE SCORECARD: how wrong, and on which side
# ═══════════════════════════════════════════════════════════════════════════

def scorecard(actual, predicted, target_utc, zone: str, january=None) -> dict:
    """Every metric, in kW (MAPE in %). error = forecast - actual.

    mae, rmse, mape_pct    the usual sizes of the error
    bias                   mean error: negative = forecasts too LOW on average
    under_mae              mean of max(actual - forecast, 0) over ALL hours: the
                           SHORTAGE side (the plant was asked for too little).
                           WHY over all hours: then under_mae + over_mae = mae,
                           so you can read how the error splits
    over_mae               mean of max(forecast - actual, 0): the surplus side
    worst_under            the biggest single shortfall (kW) and when it happened
    january_mae            MAE over the targets on the `january` local dates
    season_mae             MAE per season of the target hour
    """
    actual = np.asarray(actual, dtype=float).ravel()
    predicted = np.asarray(predicted, dtype=float).ravel()
    times = as_utc(np.asarray(target_utc).ravel())
    known = ~np.isnan(actual)
    actual, predicted, times = actual[known], predicted[known], times[known]
    error = predicted - actual
    short = np.maximum(-error, 0.0)
    worst = int(np.argmax(short))
    card = {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error ** 2).mean())),
        "mape_pct": float((np.abs(error) / np.abs(actual)).mean() * 100.0),
        "bias": float(error.mean()),
        "under_mae": float(short.mean()),
        "over_mae": float(np.maximum(error, 0.0).mean()),
        "worst_under": float(short[worst]),
        "worst_under_at": str(times[worst].tz_convert(zone)),
        "hours": int(len(error)),
    }
    dates = local_date(times, zone)
    if january is not None:
        inside = (dates >= january[0]) & (dates <= january[1])
        card["january_mae"] = float(np.abs(error[inside]).mean()) if inside.any() else None
    seasons = calendar(times, zone)["season"].to_numpy()
    card["season_mae"] = {name: float(np.abs(error[seasons == name]).mean())
                          for name in SEASONS if (seasons == name).any()}
    return card


# ═══════════════════════════════════════════════════════════════════════════
# STEP 9 — SAVE AND LOAD THE WINNER (smart_grid_ai/nuclear_forecaster/trained_model/nuclear_forecast.*)
# ═══════════════════════════════════════════════════════════════════════════

def save_winner(model, report: dict, folder: Path = TRAINED_MODEL) -> Path:
    """Save the winning model and the contest report.

    A neural net goes to nuclear_forecast.pt (weights + scaling, plain tensors
    and numbers, so it loads with torch.load(weights_only=True)). Boosting goes
    to nuclear_forecast.joblib (scikit-learn's own format). The naive baseline
    has nothing to save. nuclear_forecast.json always says which one won and
    holds every contestant's scores.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for old in (folder / f"{MODEL_NAME}.pt", folder / f"{MODEL_NAME}.joblib"):
        old.unlink(missing_ok=True)                    # never leave a stale winner beside the new one
    path = None
    if model.family in ("mlp", "lstm"):
        import torch
        path = folder / f"{MODEL_NAME}.pt"
        torch.save(model.checkpoint(), path)
    elif model.family == "boosting":
        import joblib
        path = folder / f"{MODEL_NAME}.joblib"
        joblib.dump(model, path)
    report = {**report, "winner": model.name, "winner_family": model.family, "winner_target": model.target,
              "winner_file": path.name if path else None}
    (folder / f"{MODEL_NAME}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return folder / f"{MODEL_NAME}.json"


def load_forecaster(folder: Path = TRAINED_MODEL):
    """The saved winner, ready to predict (read through nuclear_forecast.json)."""
    folder = Path(folder)
    report_path = folder / f"{MODEL_NAME}.json"
    if not report_path.exists():
        raise FileNotFoundError(f"{report_path} is missing. Train first:\n    python smart_grid_ai/nuclear_forecaster/train_nuclear_forecaster.py")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    family, file = report["winner_family"], report["winner_file"]
    if family == "naive":
        return SeasonalNaive()
    if family == "boosting":
        import joblib
        return joblib.load(folder / file)
    import torch
    checkpoint = torch.load(folder / file, weights_only=True)
    return {"mlp": MLPForecaster, "lstm": LSTMForecaster}[family].from_checkpoint(checkpoint)


def forecast_day(model, log: pd.DataFrame, forecast: pd.DataFrame, issue_utc) -> pd.Series:
    """The planner's call: at `issue_utc` (a local midnight), the next 24 hours'
    nuclear_needed_kw, indexed by each target hour (UTC). Uses only the log
    BEFORE the issue and that day's weather forecast."""
    one = build_samples(log, forecast, issues=[pd.Timestamp(issue_utc)])
    values = model.predict(one)[0]
    return pd.Series(values, index=pd.DatetimeIndex(one.target_utc[0]).tz_localize("UTC"), name=NEED)
