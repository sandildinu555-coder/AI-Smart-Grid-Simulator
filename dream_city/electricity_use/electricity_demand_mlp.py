"""The demand model: weather + time -> per-house kW and business kW.

The Virtual City Engine needs to know what the town WOULD use under weather it
never saw: a Control Panel slider, or a generated year. So the model learns
demand from the weather and the clock only. It never sees past demand: the
engine can't know the real past demand of a weather it invented.

Inputs (make_features):
    time      hour of day, day of the week, day of the year (as sin/cos pairs, so
              23:00 sits next to 00:00), weekend, US federal holiday
    weather   now: humidity, cloud, sunlight, wind, rain
    heat      heating degrees max(0, 18 - T) and cooling degrees max(0, T - 22),
              now and for the mean temperature of the past 3, 24, 72 and 168 hours:
              houses respond to heat with a lag (walls and air store it)

Temperature only enters through the degrees, so "colder than 18 C" and "hotter
than 22 C" each push demand up from a flat comfort band: the hockey stick.

The models (see dream_city/electricity_use/train_electricity_demand_mlp.py, which trains, compares and saves them):
    ProfileBaseline      average per hour x weekday/weekend x season (no weather at all)
    gradient boosting    scikit-learn HistGradientBoostingRegressor, forced to be
                         monotonic in the degree features
    MLP                  a small PyTorch network on the same features
    structured MLP       a PyTorch network built so temperature can only push demand
                         up from the comfort band: smooth, monotonic, never negative

Rules: fitted on 2022-2023 only (scalers too); settings chosen on 2022 -> 2023;
2024 is touched once, for the final score.

Engine side: never imports Pygame.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

TZ = "America/Chicago"
# What the model learns: human behaviour, which has no formula. The data center
# is NOT a target, on purpose: its power is physics we can write down
# (IT + IT / COP(T) + overheads, dream_city/electricity_use/data_center_power.py), so a
# network would only learn that formula back, with errors, and couldn't follow
# a change in capacity it never saw.
TARGETS = ("per_house_kw", "business_kw")
HEATING_BELOW_C = 18.0
COOLING_ABOVE_C = 22.0
HISTORY_HOURS = (3, 24, 72, 168)
WEATHER = ["humidity_pct", "cloud_pct", "solar_w_m2", "wind_m_s", "precip_mm"]


# ======================================================================
# Features
# ======================================================================

def degrees(temp_c):
    """(heating degrees, cooling degrees): how far below 18 C, how far above 22 C."""
    temp_c = np.asarray(temp_c, dtype=float)
    return np.maximum(HEATING_BELOW_C - temp_c, 0.0), np.maximum(temp_c - COOLING_ABOVE_C, 0.0)


@lru_cache(maxsize=1)
def _holidays():
    """US federal holidays 2000-2040, worked out once (the engine asks every hour)."""
    return USFederalHolidayCalendar().holidays(start="2000-01-01", end="2040-12-31")


def make_features(weather: pd.DataFrame) -> pd.DataFrame:
    """Model inputs for every row of an hourly weather table (index = UTC hour start).

    History features use only the past: the mean temperature of the last N hours
    INCLUDING this one (a trailing window), never the future.
    """
    local = weather.index.tz_convert(TZ)
    features = pd.DataFrame(index=weather.index)

    hour = local.hour + local.minute / 60.0
    features["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    features["dow_sin"] = np.sin(2 * np.pi * local.day_of_week / 7)
    features["dow_cos"] = np.cos(2 * np.pi * local.day_of_week / 7)
    features["doy_sin"] = np.sin(2 * np.pi * local.day_of_year / 365.25)
    features["doy_cos"] = np.cos(2 * np.pi * local.day_of_year / 365.25)
    features["is_weekend"] = (local.day_of_week >= 5).astype(float)
    features["is_holiday"] = local.normalize().tz_localize(None).isin(_holidays()).astype(float)

    for column in WEATHER:
        features[column] = weather[column].to_numpy(dtype=float)

    temp = weather["temp_c"].astype(float)
    features["heat_now"], features["cool_now"] = degrees(temp)
    for hours in HISTORY_HOURS:
        mean = temp.rolling(hours, min_periods=1).mean()
        features[f"heat_{hours}h"], features[f"cool_{hours}h"] = degrees(mean)
    features["solar_3h"] = weather["solar_w_m2"].astype(float).rolling(3, min_periods=1).mean()
    return features


def targets(table: pd.DataFrame, dataset_houses: int = 2000) -> pd.DataFrame:
    """What the models learn: one house's kW, and the five facilities' kW."""
    return pd.DataFrame({"per_house_kw": table["houses_kw"] / dataset_houses,
                         "business_kw": table["business_kw"]}, index=table.index)


def monotonic_constraints(columns) -> list[int]:
    """+1 for every heating/cooling degree feature (more degrees never means less
    demand), 0 for everything else: this is what forces the hockey stick."""
    return [1 if name.startswith(("heat_", "cool_")) else 0 for name in columns]


# ======================================================================
# Metrics (scored on kW, the real units)
# ======================================================================

def mae(actual, predicted):
    """Mean absolute error: the typical miss, in kW."""
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def rmse(actual, predicted):
    """Root mean squared error: like MAE, but big misses count extra."""
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def mape(actual, predicted):
    """Mean absolute percentage error. Safe here: demand never gets near zero
    (one house uses at least 0.4 kW, the facilities 425 kW)."""
    actual = np.asarray(actual, dtype=float)
    return float(np.mean(np.abs(actual - np.asarray(predicted)) / actual) * 100.0)


# ======================================================================
# The models
# ======================================================================

def season_of(index: pd.DatetimeIndex) -> np.ndarray:
    month = index.tz_convert(TZ).month
    return np.array(["winter", "spring", "summer", "fall"])[(month % 12) // 3]


class ProfileBaseline:
    """The average demand for each (hour of day, weekend or not, season), from training rows."""

    kind = "profile"

    def fit(self, weather: pd.DataFrame, y: pd.DataFrame):
        self.table = y.groupby(self._keys(weather.index)).mean()
        return self

    @staticmethod
    def _keys(index):
        local = index.tz_convert(TZ)
        return [local.hour, (local.day_of_week >= 5), season_of(index)]

    def predict(self, weather: pd.DataFrame) -> pd.DataFrame:
        keys = pd.MultiIndex.from_arrays(self._keys(weather.index))
        return pd.DataFrame(self.table.reindex(keys).to_numpy(), index=weather.index, columns=self.table.columns)


class BoostedDemand:
    """One HistGradientBoostingRegressor per target, monotonic in the degree features."""

    kind = "boosting"

    def __init__(self, learning_rate=0.05, max_leaf_nodes=31, max_iter=500, seed=0):
        self.params = dict(learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes, max_iter=max_iter)
        self.seed = seed

    def fit(self, weather: pd.DataFrame, y: pd.DataFrame):
        from sklearn.ensemble import HistGradientBoostingRegressor

        x = make_features(weather)
        self.columns = list(x.columns)
        self.models = {}
        for name in TARGETS:
            model = HistGradientBoostingRegressor(**self.params, monotonic_cst=monotonic_constraints(self.columns),
                                                  random_state=self.seed)
            self.models[name] = model.fit(x.to_numpy(), y[name].to_numpy())
        return self

    def predict_features(self, x: pd.DataFrame) -> pd.DataFrame:
        values = {name: np.maximum(model.predict(x[self.columns].to_numpy()), 0.0)
                  for name, model in self.models.items()}
        return pd.DataFrame(values, index=x.index)

    def predict(self, weather: pd.DataFrame) -> pd.DataFrame:
        return self.predict_features(make_features(weather))


class MLPDemand:
    """A small PyTorch network: features -> (one house's kW, business kW).

    Inputs are standardised with means and spreads from the TRAINING rows only.
    Each output is softplus(...) x that target's training mean, so it can never
    be negative and starts near a sensible size.
    """

    kind = "mlp"

    def __init__(self, hidden=64, epochs=60, learning_rate=1e-3, batch_size=256, seed=0):
        self.hidden, self.epochs, self.learning_rate = hidden, epochs, learning_rate
        self.batch_size, self.seed = batch_size, seed

    def _network(self, n_inputs):
        import torch.nn as nn
        return nn.Sequential(nn.Linear(n_inputs, self.hidden), nn.SiLU(),
                             nn.Linear(self.hidden, self.hidden), nn.SiLU(),
                             nn.Linear(self.hidden, len(TARGETS)), nn.Softplus())

    def fit(self, weather: pd.DataFrame, y: pd.DataFrame, validation=None):
        """Train. With validation=(weather, y) it also records the validation MAE
        after every epoch (used to choose how many epochs to train)."""
        import torch

        torch.manual_seed(self.seed)
        x = make_features(weather)
        self.columns = list(x.columns)
        self.mean = x.mean().to_numpy()
        self.std = x.std().replace(0, 1).to_numpy()
        self.scale = y[list(TARGETS)].mean().to_numpy()

        inputs = torch.tensor((x.to_numpy() - self.mean) / self.std, dtype=torch.float32)
        outputs = torch.tensor(y[list(TARGETS)].to_numpy() / self.scale, dtype=torch.float32)
        self.net = self._network(inputs.shape[1])
        optimiser = torch.optim.Adam(self.net.parameters(), lr=self.learning_rate)
        generator = torch.Generator().manual_seed(self.seed)
        self.history = []
        for _ in range(self.epochs):
            self.net.train()
            order = torch.randperm(len(inputs), generator=generator)
            for start in range(0, len(inputs), self.batch_size):
                batch = order[start:start + self.batch_size]
                optimiser.zero_grad()
                loss = torch.nn.functional.mse_loss(self.net(inputs[batch]), outputs[batch])
                loss.backward()
                optimiser.step()
            if validation is not None:
                predicted = self.predict(validation[0])
                self.history.append(np.mean([mae(validation[1][t], predicted[t]) / self.scale[i]
                                             for i, t in enumerate(TARGETS)]))
        return self

    # Saving: keep the network's weights, not the network object, and rebuild it on
    # load. (Pickling a PyTorch module ties the file to the code's exact layout.)
    def __getstate__(self):
        state = dict(self.__dict__)
        net = state.pop("net", None)
        if net is not None:
            state["_weights"] = {k: v.detach().cpu() for k, v in net.state_dict().items()}
            state["_n_inputs"] = self._inputs_count()
        return state

    def __setstate__(self, state):
        weights = state.pop("_weights", None)
        n_inputs = state.pop("_n_inputs", None)
        self.__dict__.update(state)
        if weights is not None:
            self.net = self._network(n_inputs)
            self.net.load_state_dict(weights)

    def _inputs_count(self):
        return len(self.columns)

    def predict_features(self, x: pd.DataFrame) -> pd.DataFrame:
        import torch

        self.net.eval()
        with torch.no_grad():
            scaled = torch.tensor((x[self.columns].to_numpy() - self.mean) / self.std, dtype=torch.float32)
            values = self.net(scaled).numpy() * self.scale
        return pd.DataFrame(values, index=x.index, columns=list(TARGETS))

    def predict(self, weather: pd.DataFrame) -> pd.DataFrame:
        return self.predict_features(make_features(weather))


class StructuredMLPDemand(MLPDemand):
    """An MLP built so its temperature response is a hockey stick.

        demand = base + h1 * H + h2 * H**2 + c1 * C + c2 * C**2

    H and C mix the heating and cooling degree features (now, past 3/24/72/168 h)
    with weights that can't be negative. base, h1, h2, c1, c2 come from a small
    network on everything else (time of day, season, humidity, sun, wind...), and
    each goes through softplus, so none can be negative.

    So, by construction: demand never falls when it gets further from the 18-22 C
    comfort band (monotonic), never jumps (continuous), never goes negative, and
    keeps rising past the hottest week it was trained on (a tree goes flat there).
    """

    kind = "structured_mlp"

    def _inputs_count(self):
        return len(self._other)

    def _split(self, x):
        degree = [c for c in self.columns if c.startswith(("heat_", "cool_"))]
        other = [c for c in self.columns if c not in degree]
        return degree, other

    def _network(self, n_inputs):
        import torch
        import torch.nn as nn

        heat = [i for i, c in enumerate(self._degree) if c.startswith("heat_")]
        cool = [i for i, c in enumerate(self._degree) if c.startswith("cool_")]
        hidden, targets = self.hidden, len(TARGETS)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.trunk = nn.Sequential(nn.Linear(n_inputs, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                           nn.Linear(hidden, 5 * targets))
                self.heat_mix = nn.Parameter(torch.zeros(targets, len(heat)))
                self.cool_mix = nn.Parameter(torch.zeros(targets, len(cool)))

            def forward(self, other, degree):
                soft = nn.functional.softplus
                base, h1, h2, c1, c2 = soft(self.trunk(other)).reshape(len(other), 5, targets).unbind(1)
                h = degree[:, heat] / 10.0
                c = degree[:, cool] / 10.0
                big_h = (h.unsqueeze(1) * soft(self.heat_mix)).sum(-1) / len(heat)     # (rows, targets), >= 0
                big_c = (c.unsqueeze(1) * soft(self.cool_mix)).sum(-1) / len(cool)
                return base + h1 * big_h + h2 * big_h ** 2 + c1 * big_c + c2 * big_c ** 2

        return Net()

    def fit(self, weather, y, validation=None):
        import torch

        torch.manual_seed(self.seed)
        x = make_features(weather)
        self.columns = list(x.columns)
        self._degree, self._other = self._split(x)
        other = x[self._other]
        self.mean, self.std = other.mean().to_numpy(), other.std().replace(0, 1).to_numpy()
        self.scale = y[list(TARGETS)].mean().to_numpy()

        o = torch.tensor((other.to_numpy() - self.mean) / self.std, dtype=torch.float32)
        d = torch.tensor(x[self._degree].to_numpy(), dtype=torch.float32)          # degrees stay in degrees
        outputs = torch.tensor(y[list(TARGETS)].to_numpy() / self.scale, dtype=torch.float32)
        self.net = self._network(o.shape[1])
        optimiser = torch.optim.Adam(self.net.parameters(), lr=self.learning_rate)
        generator = torch.Generator().manual_seed(self.seed)
        self.history = []
        for _ in range(self.epochs):
            self.net.train()
            order = torch.randperm(len(o), generator=generator)
            for start in range(0, len(o), self.batch_size):
                batch = order[start:start + self.batch_size]
                optimiser.zero_grad()
                loss = torch.nn.functional.mse_loss(self.net(o[batch], d[batch]), outputs[batch])
                loss.backward()
                optimiser.step()
            if validation is not None:
                predicted = self.predict(validation[0])
                self.history.append(np.mean([mae(validation[1][t], predicted[t]) / self.scale[i]
                                             for i, t in enumerate(TARGETS)]))
        return self

    def predict_features(self, x):
        import torch

        self.net.eval()
        with torch.no_grad():
            o = torch.tensor((x[self._other].to_numpy() - self.mean) / self.std, dtype=torch.float32)
            d = torch.tensor(x[self._degree].to_numpy(), dtype=torch.float32)
            values = self.net(o, d).numpy() * self.scale
        return pd.DataFrame(values, index=x.index, columns=list(TARGETS))


# ======================================================================
# Saving and loading the chosen model
# ======================================================================

@dataclass
class SavedDemandModel:
    """What dream_city/electricity_use/trained_model/demand_model.joblib holds: the model plus its report card."""
    model: object
    report: dict

    def predict(self, weather: pd.DataFrame) -> pd.DataFrame:
        return self.model.predict(weather)

    def predict_features(self, features: pd.DataFrame) -> pd.DataFrame:
        return self.model.predict_features(features)


def save(model, report: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(SavedDemandModel(model, report), path)
    path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def load(path: Path) -> SavedDemandModel:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} is missing. Train it first:\n    python dream_city/electricity_use/train_electricity_demand_mlp.py")
    return joblib.load(path)
