"""The LSTM weather generator (step 5): an hour-by-hour weather sampler.

An LSTM reads the weather one hour at a time. After each hour it predicts a
probability distribution for the NEXT hour of all six weather values; we draw
one sample from it, feed the sample back in as the "current" hour, and repeat.
That is autoregressive generation: like a language model writing a sentence
word by word, this writes a year hour by hour.

How each value is modelled (so that physics can't be broken):

    temperature   a mixture of Gaussians in deg C
    humidity      a mixture of Gaussians on logit(h / 100): any sample maps
                  back inside 0..100 %
    cloud         the same as humidity
    rain          two parts: P(wet hour) (a Bernoulli), then if wet, a mixture
                  of Gaussians on log(mm): never negative, mostly dry
    sunlight      the clear-sky index k = sun / clear sky, a mixture on logit(k):
                  0 < k < 1, and sun = k x pvlib clear sky, so it is 0 at night
                  and never above the clear sky. At dawn, dusk and night (clear
                  sky under 20 W/m2) k is not measured: it carries over.
    wind          a mixture of Gaussians on log(m/s): never negative

Within one hour the values are drawn in a chain, each head seeing the values
already drawn for that hour: temperature -> humidity -> cloud -> rain ->
sunlight -> wind. So a rainy hour gets clouds and dim sun in the same hour,
not just "on average".

Temperature, humidity, cloud and wind are modelled as ANOMALIES: departures
from a smooth normal for that hour of that day of the year (fit_scalers), the
classic trick of weather generators since Richardson (1981). The seasons then
come from the normal; the LSTM only has to make realistic departures.

Training is maximum likelihood with teacher forcing: the network sees the real
previous hour and is scored by how probable it found the real next hour
(negative log-likelihood, NLL). Free running then feeds it its OWN samples,
where tiny one-step biases pile up (one_step_shifts explains the drift
calibration that removes them). Everything (scalers and calibration included)
is fitted only on training rows (check_training_only refuses 2024).

Engine side: never imports Pygame.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from dream_city.city_engine import HOUR, clear_sky_hourly
from dream_city.folders import WEATHER_LSTM
from dream_city.weather.weather_generator import (
    BRIGHT_W_M2,
    STANDARD_OFFSET,
    WET_MM,
    check_training_only,
    enforce_physics,
    logit,
    sigmoid,
)

# What the network reads about one hour, in this order (all standardised).
STATE = ("temp", "humidity", "cloud", "wet", "rain", "k", "wind")
# These four are modelled as departures from their normal for the hour and day of the year.
SEASONAL = ("temp", "humidity", "cloud", "wind")
# The chain: each head sees the network's memory plus this many of the same
# hour's STATE values, already drawn (rain draws two: wet, then how much).
CHAIN = {"temp": 0, "humidity": 1, "cloud": 2, "rain": 3, "k": 5, "wind": 6}
N_CALENDAR = 6           # hour of day (sin, cos), day of year (sin, cos), clear sky, bright flag
HEAD_UNITS = 32
EPS_PCT = 0.005          # humidity and cloud are squeezed into [0.5 %, 99.5 %] before the logit
EPS_K = 0.01             # k into [0.01, 0.99]
MIN_WIND = 0.05          # m/s, before the log
LOG_SIGMA = (-4.0, 2.0)  # each Gaussian's spread, in standardised units: 0.02 to 7.4


# ======================================================================
# Turning weather into numbers the network models, and back
# ======================================================================

def _transformed(table: pd.DataFrame):
    """Each value on the scale the network models (before standardising), plus
    the wet-hour and bright-hour flags."""
    precip = table["precip_mm"].to_numpy(dtype=float)
    wet = precip >= WET_MM
    bright = table["clear_w_m2"].to_numpy(dtype=float) >= BRIGHT_W_M2
    values = {
        "temp": table["temp_c"].to_numpy(dtype=float),
        "humidity": logit(np.clip(table["humidity_pct"].to_numpy(dtype=float) / 100.0, EPS_PCT, 1 - EPS_PCT)),
        "cloud": logit(np.clip(table["cloud_pct"].to_numpy(dtype=float) / 100.0, EPS_PCT, 1 - EPS_PCT)),
        "rain": np.log1p(precip),                                                   # input: every hour
        "amount": np.where(wet, np.log(np.maximum(precip, WET_MM)), np.nan),       # target: wet hours only
        "k": logit(np.clip(table["k"].to_numpy(dtype=float), EPS_K, 1 - EPS_K)),
        "wind": np.log(np.maximum(table["wind_m_s"].to_numpy(dtype=float), MIN_WIND)),
    }
    return values, wet, bright


def harmonics(hours_utc) -> np.ndarray:
    """The basis of a smooth "normal": waves over the day of the year (1 and 2
    cycles per year) times waves over the hour of the day (1, 2 and 3 cycles per
    day), Houston standard time. 5 x 7 = 35 columns; the products let the daily
    swing change with the season."""
    standard = pd.DatetimeIndex(hours_utc).tz_convert(None) + STANDARD_OFFSET
    hour = standard.hour.to_numpy() + 0.5
    day = standard.day_of_year.to_numpy() - 1 + hour / 24.0
    yearly = [np.ones_like(day)] + [f(2 * np.pi * k * day / 365.25) for k in (1, 2) for f in (np.sin, np.cos)]
    daily = [np.ones_like(hour)] + [f(2 * np.pi * k * hour / 24.0) for k in (1, 2, 3) for f in (np.sin, np.cos)]
    return np.column_stack([y * d for y in yearly for d in daily])


def _centre(name: str, scaler: dict, basis: np.ndarray):
    """The value the standardised number is measured from: the normal for that
    hour (seasonal values) or one constant mean (the rest)."""
    if scaler.get("normal"):
        return basis @ np.asarray(scaler["normal"])
    return scaler["mean"]


def standardise(name: str, values, scaler: dict, basis: np.ndarray):
    return (values - _centre(name, scaler, basis)) / scaler["std"]


def unstandardise(name: str, z, scaler: dict, basis: np.ndarray):
    return z * scaler["std"] + _centre(name, scaler, basis)


def fit_scalers(train: pd.DataFrame) -> dict:
    """How to standardise every value, fitted on the TRAINING hours only.

    Temperature, humidity, cloud and wind become ANOMALIES: their departure
    from the training years' normal for that hour of that day of the year (a
    least-squares fit on the harmonics basis), divided by the departures'
    spread. The LSTM then models departures, which decay back to zero, so a
    generated year keeps the seasons by construction. Rain and k use one mean.
    Also kept: the lowest and highest standardised value seen (the sampler's
    guard rails).
    """
    check_training_only(train)
    values, _, bright = _transformed(train)
    basis = harmonics(train.index)
    scalers = {}
    for name, v in values.items():
        rows = bright if name == "k" else ~np.isnan(v)
        if name in SEASONAL:
            normal = np.linalg.lstsq(basis[rows], v[rows], rcond=None)[0]
            scaler = {"normal": normal.tolist(), "mean": 0.0}
        else:
            scaler = {"normal": None, "mean": float(v[rows].mean())}
        departures = v[rows] - _centre(name, scaler, basis[rows])
        scaler["std"] = float(departures.std())
        scaler["low"] = float(departures.min() / scaler["std"])
        scaler["high"] = float(departures.max() / scaler["std"])
        scalers[name] = scaler
    return scalers


def calendar_features(hours_utc: pd.DatetimeIndex, clear_w_m2) -> np.ndarray:
    """What the network knows about the hour it predicts: the time of day and of
    the year (Houston standard time, as circles: 23:00 sits next to 00:00), how
    strong the clear-sky sun is, and whether it is light (clear sky >= 20 W/m2)."""
    standard = pd.DatetimeIndex(hours_utc).tz_convert(None) + STANDARD_OFFSET
    hour = standard.hour.to_numpy() + 0.5                       # the middle of the hour
    day = standard.day_of_year.to_numpy() - 1 + hour / 24.0
    clear = np.asarray(clear_w_m2, dtype=float)
    return np.column_stack([
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * day / 365.25), np.cos(2 * np.pi * day / 365.25),
        clear / 1000.0, (clear >= BRIGHT_W_M2).astype(float),
    ])


def encode(table: pd.DataFrame, scalers: dict):
    """(state, target, calendar) arrays for a weather table, one row per hour.

    state   what the network reads (STATE order); k carries over at night
    target  what it is scored on: the same, except the rain column holds
            log(mm) only for wet hours and the k column only bright hours (NaN
            elsewhere: those hours aren't scored for that value)
    """
    values, wet, bright = _transformed(table)
    basis = harmonics(table.index)
    z = {name: standardise(name, values[name], s, basis) for name, s in scalers.items()}
    state = np.column_stack([z["temp"], z["humidity"], z["cloud"], wet.astype(float), z["rain"], z["k"], z["wind"]])
    target = state.copy()
    target[:, STATE.index("rain")] = z["amount"]
    target[:, STATE.index("k")] = np.where(bright, z["k"], np.nan)
    calendar = calendar_features(table.index, table["clear_w_m2"].to_numpy(dtype=float))
    return state.astype(np.float32), target.astype(np.float32), calendar.astype(np.float32)


def decode(z: np.ndarray, rain_mm: np.ndarray, hours, clear_w_m2: np.ndarray, scalers: dict) -> pd.DataFrame:
    """Standardised STATE rows back to weather in real units."""
    basis = harmonics(hours)

    def back(name):
        return unstandardise(name, z[:, STATE.index(name)], scalers[name], basis)

    k = sigmoid(back("k"))
    return pd.DataFrame({
        "temp_c": back("temp"),
        "humidity_pct": 100.0 * sigmoid(back("humidity")),
        "precip_mm": rain_mm,
        "cloud_pct": 100.0 * sigmoid(back("cloud")),
        "solar_w_m2": k * clear_w_m2,
        "wind_m_s": np.exp(back("wind")),
        "clear_w_m2": clear_w_m2,
        "k": k,
    }, index=pd.DatetimeIndex(hours, name="hour_utc"))


# ======================================================================
# The network and its probability distributions
# ======================================================================

class WeatherNet(nn.Module):
    """An LSTM (the memory of the weather so far) plus one small head per value.

    Each head outputs a mixture of `components` Gaussians: for each component a
    weight (logit), a mean and a log spread. The rain head outputs one more
    number first: the logit of P(wet hour).
    """

    def __init__(self, hidden: int = 64, components: int = 3):
        super().__init__()
        self.lstm = nn.LSTM(len(STATE) + N_CALENDAR, hidden, batch_first=True)
        self.heads = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(hidden + seen, HEAD_UNITS), nn.Tanh(),
                                nn.Linear(HEAD_UNITS, 3 * components + (1 if name == "rain" else 0)))
            for name, seen in CHAIN.items()
        })


def mixture_nll(params: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """-log p(z) under the mixture in `params` (last dimension: K logits, K means,
    K log spreads). Computed with logsumexp so tiny probabilities don't underflow."""
    k = params.shape[-1] // 3
    log_weight = F.log_softmax(params[..., :k], dim=-1)
    mean = params[..., k:2 * k]
    log_sigma = params[..., 2 * k:].clamp(*LOG_SIGMA)
    log_density = (-0.5 * ((z.unsqueeze(-1) - mean) / log_sigma.exp()) ** 2
                   - log_sigma - 0.5 * math.log(2 * math.pi))
    return -torch.logsumexp(log_weight + log_density, dim=-1)


def loss_terms(net: WeatherNet, state, calendar, target) -> dict:
    """Teacher forcing: from real hour t (plus hour t+1's calendar) predict hour
    t+1, scoring every value by its NLL. Inputs are (batch, hours, columns).
    Returns name -> (NLL per predicted hour, which hours count)."""
    hidden, _ = net.lstm(torch.cat([state[:, :-1], calendar[:, 1:]], dim=-1))
    drawn, goal = state[:, 1:], target[:, 1:]
    terms = {}
    for name, seen in CHAIN.items():
        params = net.heads[name](torch.cat([hidden, drawn[..., :seen]], dim=-1))
        if name == "rain":
            wet = goal[..., STATE.index("wet")]
            terms["wet"] = (F.binary_cross_entropy_with_logits(params[..., 0], wet, reduction="none"),
                            torch.ones_like(wet, dtype=torch.bool))
            params = params[..., 1:]
        z = goal[..., STATE.index(name)]
        terms[name] = (mixture_nll(params, torch.nan_to_num(z)), ~torch.isnan(z))
    return terms


def total_nll(terms: dict, skip: int = 0) -> torch.Tensor:
    """The loss: each value's mean NLL over the hours that count, summed over values.
    `skip` leaves out the first predicted hours (the LSTM's memory is still empty)."""
    total = 0.0
    for values, counts in terms.values():
        values, counts = values[:, skip:], counts[:, skip:]
        total = total + (values * counts).sum() / counts.sum().clamp(min=1)
    return total


@torch.no_grad()
def sequence_nll(net: WeatherNet, series, skip: int) -> float:
    """Mean NLL per hour over one long sequence, ignoring the first `skip` hours
    (they only warm up the LSTM's memory)."""
    net.eval()
    state, target, calendar = (torch.from_numpy(a).unsqueeze(0) for a in series)
    return float(total_nll(loss_terms(net, state, calendar, target), skip=skip))


def train_network(net: WeatherNet, series, epochs: int, validation=None, lr: float = 2e-3, batch_size: int = 32,
                  window: int = 336, burn_in: int = 24, patience: int | None = None, seed: int = 0, log=None):
    """Mini-batches of two-week windows. One epoch = as many windows as the data
    has days, each starting at a random hour (so every hour is seen ~14 times).
    The first `burn_in` hours of each window aren't scored: the memory starts empty.

    validation: ((state, target, calendar), skip) scored after every epoch; the
    best epoch's weights are kept, and with `patience` training stops after that
    many epochs without improvement.
    Returns (history, best_epoch).
    """
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    state, target, calendar = (torch.from_numpy(a) for a in series)
    n = len(state)
    if n <= window + 1:
        window = n - 2
        burn_in = min(burn_in, window // 4)
    per_epoch = max(1, n // 24)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    history, best_epoch, best_score, best_weights = [], epochs, math.inf, None
    for epoch in range(1, epochs + 1):
        net.train()
        starts = torch.randint(0, n - window, (per_epoch,), generator=rng)
        losses = []
        for i in range(0, per_epoch, batch_size):
            rows = starts[i:i + batch_size, None] + torch.arange(window + 1)
            loss = total_nll(loss_terms(net, state[rows], calendar[rows], target[rows]), skip=burn_in)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        entry = {"epoch": epoch, "train_nll": float(np.mean(losses))}
        if validation is not None:
            entry["val_nll"] = sequence_nll(net, *validation)
            if entry["val_nll"] < best_score - 1e-4:
                best_epoch, best_score, best_weights = epoch, entry["val_nll"], copy.deepcopy(net.state_dict())
        history.append(entry)
        if log:
            log(entry)
        if validation is not None and patience and epoch - best_epoch >= patience:
            break
    if best_weights is not None:
        net.load_state_dict(best_weights)
    return history, best_epoch


@torch.no_grad()
def one_step_shifts(net: WeatherNet, series, skip: int = 24) -> dict:
    """The drift calibration, measured teacher-forced on the TRAINING hours.

    In free running every hour is built on the one before. Temperature's
    hour-to-hour persistence is ~0.99, so a small bias b in each one-step
    prediction piles up towards b / (1 - 0.99) = 100 b: a bias of 0.02 standard
    deviations, invisible in the NLL, turns a whole generated year ~2 C too
    warm. So after training we measure, for every head, how far its predicted
    mean sits from the real next hour on average (and for rain-or-not, the logit
    shift that makes the average P(wet) equal the real share of wet hours); the
    sampler removes these. Returns name -> shift (standardised units; "wet" in logits).
    """
    net.eval()
    state, target, calendar = (torch.from_numpy(a) for a in series)
    hidden, _ = net.lstm(torch.cat([state[:-1], calendar[1:]], dim=-1).unsqueeze(0))
    hidden, drawn, goal = hidden[0, skip:], state[1:][skip:], target[1:][skip:]
    shifts = {}
    for name, seen in CHAIN.items():
        params = net.heads[name](torch.cat([hidden, drawn[:, :seen]], dim=-1))
        if name == "rain":
            p_wet = torch.sigmoid(params[:, 0]).numpy().astype(float)
            shifts["wet"] = logit_shift(p_wet, float(goal[:, STATE.index("wet")].mean()))
            params = params[:, 1:]
        k = params.shape[1] // 3
        mean = (F.softmax(params[:, :k], dim=-1) * params[:, k:2 * k]).sum(dim=-1)
        z = goal[:, STATE.index(name)]
        valid = ~torch.isnan(z)
        shifts[name] = float((mean[valid] - z[valid]).mean())
    return shifts


def logit_shift(p, share: float) -> float:
    """The shift d with mean(sigmoid(logit(p) + d)) = share (found by bisection)."""
    logits = logit(np.clip(p, 1e-6, 1 - 1e-6))
    low, high = -5.0, 5.0
    for _ in range(60):
        middle = (low + high) / 2
        if sigmoid(logits + middle).mean() < share:
            low = middle
        else:
            high = middle
    return (low + high) / 2


# ======================================================================
# Sampling, in NumPy
# ======================================================================
# Generating a year is ~9,600 steps one after another (each hour needs the
# last). The matrices are tiny, so the cost is the per-call overhead, which is
# far lower in NumPy than in PyTorch: these few functions repeat the trained
# network's forward pass with its own weights (tests check they match torch).

def numpy_weights(net: WeatherNet):
    """The trained weights as NumPy arrays: (LSTM: W_ih^T, W_hh^T, bias), {head: (W1^T, b1, W2^T, b2)}."""
    w = {name: value.detach().cpu().numpy().astype(np.float64) for name, value in net.state_dict().items()}
    lstm = (w["lstm.weight_ih_l0"].T, w["lstm.weight_hh_l0"].T, w["lstm.bias_ih_l0"] + w["lstm.bias_hh_l0"])
    heads = {name: (w[f"heads.{name}.0.weight"].T, w[f"heads.{name}.0.bias"],
                    w[f"heads.{name}.2.weight"].T, w[f"heads.{name}.2.bias"]) for name in CHAIN}
    return lstm, heads


def lstm_step(x, h, c, w_ih, w_hh, bias):
    """One LSTM step (PyTorch's gate order: input, forget, candidate, output).
        gates = x W_ih + h W_hh + b
        c' = forget * c + input * candidate        (the long memory)
        h' = output * tanh(c')                     (what the heads read)
    """
    gates = x @ w_ih + h @ w_hh + bias
    n = h.shape[1]
    i, f = sigmoid(gates[:, :n]), sigmoid(gates[:, n:2 * n])
    g, o = np.tanh(gates[:, 2 * n:3 * n]), sigmoid(gates[:, 3 * n:])
    c = f * c + i * g
    return o * np.tanh(c), c


def head_forward(x, w1, b1, w2, b2):
    """A head: Linear -> tanh -> Linear (the mixture's parameters)."""
    return np.tanh(x @ w1 + b1) @ w2 + b2


def sample_mixture(params, uniform, normal, low=-np.inf, high=np.inf):
    """One draw per row from the mixture in `params` (K logits, K means, K log
    spreads): the uniform number picks a component by its weight, the normal
    number places the draw inside it; then the guard rails [low, high]."""
    k = params.shape[1] // 3
    logits = params[:, :k]
    weight = np.exp(logits - logits.max(axis=1, keepdims=True))
    weight /= weight.sum(axis=1, keepdims=True)
    which = np.minimum((uniform[:, None] > np.cumsum(weight, axis=1)).sum(axis=1), k - 1)
    rows = np.arange(len(params))
    mean = params[rows, k + which]
    sigma = np.exp(np.clip(params[rows, 2 * k + which], *LOG_SIGMA))
    return np.clip(mean + sigma * normal, low, high)


def shift_means(params, shift: float):
    """The same mixture moved by -shift: every component's mean (the drift calibration)."""
    if not shift:
        return params
    k = params.shape[1] // 3
    moved = params.copy()
    moved[:, k:2 * k] -= shift
    return moved


# ======================================================================
# The generator
# ======================================================================

class LSTMWeatherGenerator:
    """Fit on training years, then write new years hour by hour.

    spinup_hours  generation starts this long before the asked-for first hour,
                  from the training years' average weather and an empty memory;
                  the spin-up is thrown away, so the start is forgotten.
    margin        guard rails for the sampler: every drawn value stays within
                  the training years' lowest and highest value, widened by
                  `margin` standard deviations (stops a rare tail draw from
                  feeding back into a runaway; e.g. rain stays under ~2x the
                  wettest training hour).
    shifts        the drift calibration (one_step_shifts), fitted on the
                  training hours after training; {} = none.
    """

    name = "LSTM"

    def __init__(self, site, scalers: dict, hidden: int = 64, components: int = 3,
                 spinup_hours: int = 720, margin: float = 0.5, report: dict | None = None,
                 shifts: dict | None = None):
        self.site, self.scalers = site, scalers
        self.hidden, self.components = hidden, components
        self.spinup_hours, self.margin = spinup_hours, margin
        self.net = WeatherNet(hidden, components)
        self.report = report or {}
        self.shifts = dict(shifts or {})

    @property
    def config(self) -> dict:
        return {"hidden": self.hidden, "components": self.components,
                "spinup_hours": self.spinup_hours, "margin": self.margin}

    # ------------------------------------------------------------------ fitting

    @classmethod
    def fit(cls, train: pd.DataFrame, site, epochs: int, validation: pd.DataFrame | None = None,
            warmup_hours: int = 336, patience: int | None = None, seed: int = 0, log=None,
            calibrate: bool = True, **config):
        """Fit scalers and network on `train` (training years only), then (if
        `calibrate`) the drift calibration on the same training hours.

        validation: a later table (also before 2024) scored after every epoch,
        with the last `warmup_hours` of `train` run first to warm the memory up;
        the best epoch is kept.
        """
        check_training_only(train)
        generator = cls(site, fit_scalers(train), **config)
        series = encode(train, generator.scalers)
        scored = None
        if validation is not None:
            check_training_only(validation)
            joined = pd.concat([train.iloc[-warmup_hours:], validation])
            scored = (encode(joined, generator.scalers), warmup_hours - 1)
        history, best = train_network(generator.net, series, epochs, validation=scored,
                                      patience=patience, seed=seed, log=log)
        if calibrate:
            generator.shifts = one_step_shifts(generator.net, series)
        generator.report = {"epochs_run": len(history), "best_epoch": best, "history": history,
                            "train_first": str(local_date(train.index[0])),
                            "train_last": str(local_date(train.index[-1])),
                            "drift_shifts": generator.shifts}
        return generator

    def nll(self, table: pd.DataFrame, warmup_hours: int = 336) -> float:
        """Mean NLL per hour of a table, after `warmup_hours` of it warm the memory up."""
        return sequence_nll(self.net, encode(table, self.scalers), warmup_hours - 1)

    # ------------------------------------------------------------------ sampling

    def generate(self, first_hour_utc, n_hours: int, seed: int = 0) -> pd.DataFrame:
        return self.generate_many(first_hour_utc, n_hours, [seed])[0]

    def generate_many(self, first_hour_utc, n_hours: int, seeds) -> list[pd.DataFrame]:
        """One weather table per seed, all generated side by side (a batch).
        Each member draws its random numbers from its own seed, all up front."""
        first = pd.Timestamp(first_hour_utc).tz_convert("UTC")
        hours = pd.date_range(first - self.spinup_hours * HOUR, periods=self.spinup_hours + n_hours,
                              freq="h", name="hour_utc")
        clear = clear_sky_hourly(self.site, hours)
        bright = clear >= BRIGHT_W_M2
        calendar = calendar_features(hours, clear)
        steps, members = len(hours), len(seeds)
        draws = [np.random.default_rng(seed) for seed in seeds]
        uniform = np.stack([d.random((steps, 7)) for d in draws], axis=1)            # (steps, members, 7)
        normal = np.stack([d.standard_normal((steps, 6)) for d in draws], axis=1)    # (steps, members, 6)

        (w_ih, w_hh, bias), heads = numpy_weights(self.net)
        rails = {name: (s["low"] - self.margin, s["high"] + self.margin) for name, s in self.scalers.items()}
        amount, rain_in = self.scalers["amount"], self.scalers["rain"]
        shifts = self.shifts

        def draw(name, inputs, u, g, rail=None, params=None):
            """Sample one value of the chain: head -> drift calibration -> mixture -> guard rails."""
            params = head_forward(inputs, *heads[name]) if params is None else params
            return sample_mixture(shift_means(params, shifts.get(name, 0.0)), u, g, *rails[rail or name])

        state = np.zeros((members, len(STATE)))             # the training years' average hour, dry
        h = np.zeros((members, self.hidden))
        c = np.zeros((members, self.hidden))
        states = np.empty((steps, members, len(STATE)))
        rain_mm = np.zeros((steps, members))
        states[0] = state

        for t in range(steps - 1):
            u, g = uniform[t], normal[t]
            h, c = lstm_step(np.hstack([state, np.broadcast_to(calendar[t + 1], (members, N_CALENDAR))]),
                             h, c, w_ih, w_hh, bias)
            new = np.empty_like(state)
            # The chain: each value sees the memory h plus the values already drawn this hour.
            new[:, 0] = draw("temp", h, u[:, 0], g[:, 0])
            new[:, 1] = draw("humidity", np.hstack([h, new[:, :1]]), u[:, 1], g[:, 1])
            new[:, 2] = draw("cloud", np.hstack([h, new[:, :2]]), u[:, 2], g[:, 2])

            rain = head_forward(np.hstack([h, new[:, :3]]), *heads["rain"])
            wet = u[:, 3] < sigmoid(rain[:, 0] + shifts.get("wet", 0.0))
            amount_z = draw("rain", None, u[:, 4], g[:, 3], rail="amount", params=rain[:, 1:])
            mm = np.where(wet, np.maximum(np.exp(amount_z * amount["std"] + amount["mean"]), WET_MM), 0.0)
            new[:, 3] = wet
            new[:, 4] = (np.log1p(mm) - rain_in["mean"]) / rain_in["std"]
            rain_mm[t + 1] = mm

            if bright[t + 1]:
                new[:, 5] = draw("k", np.hstack([h, new[:, :5]]), u[:, 5], g[:, 4])
            else:
                new[:, 5] = state[:, 5]                     # dawn, dusk, night: k carries over
            new[:, 6] = draw("wind", np.hstack([h, new[:, :6]]), u[:, 6], g[:, 5])
            state = new
            states[t + 1] = new

        keep = slice(self.spinup_hours, None)
        return [enforce_physics(decode(states[keep, m], rain_mm[keep, m], hours[keep], clear[keep], self.scalers))
                for m in range(members)]

    # ------------------------------------------------------------------ saving

    def save(self, path: Path = WEATHER_LSTM):
        """dream_city/weather/trained_model/weather_lstm.pt (weights, scalers, settings, report) plus a
        readable .json copy of the report. Only plain numbers and tensors, so it
        loads with torch.load(weights_only=True): no pickled code runs on load."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"format": 1, "config": self.config, "scalers": self.scalers, "shifts": self.shifts,
                    "state_dict": self.net.state_dict(), "report": self.report}, path)
        path.with_suffix(".json").write_text(json.dumps({"config": self.config, "scalers": self.scalers,
                                                         "shifts": self.shifts, **self.report}, indent=2))

    @classmethod
    def load(cls, site, path: Path = WEATHER_LSTM):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Train it first:\n    python dream_city/weather/train_weather_lstm.py")
        saved = torch.load(path, weights_only=True)
        generator = cls(site, saved["scalers"], report=saved["report"], shifts=saved.get("shifts"),
                        **saved["config"])
        generator.net.load_state_dict(saved["state_dict"])
        generator.net.eval()
        return generator


def local_date(hour_utc) -> str:
    return pd.Timestamp(hour_utc).tz_convert("America/Chicago").strftime("%Y-%m-%d")
