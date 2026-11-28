# Algorithm 1: forecasting tomorrow's nuclear need

Every day at 00:00 Houston time the grid brain forecasts, for the next 24 hours,

`nuclear_needed_kw = total_demand_kw − rooftop_solar_kw`

which is what the reactor and the storage must supply. It may use only what a real utility has at midnight:
- the last 168 hours of its meter log;
- that day's weather **forecast** (never the weather that really happens);
- the calendar.

The code is `smart_grid_ai/nuclear_forecaster/nuclear_forecaster.py`; this report is written by `python smart_grid_ai/nuclear_forecaster/train_nuclear_forecaster.py`.

## The protocol

- **Split by time, never shuffled:** train 2022-01-08 → 2023-10-31 (662 forecasts), validation 2023-11-01 → 2023-12-31 (61), test 2024-01-01 → 2024-12-31 (366).
- **The validation months** stop each model's training early.
- **The New Year backtest** is the same setup one year earlier: each contestant is trained again on 2022-01-08 → 2022-10-31 (stopped early on 2022-11-01 → 2022-12-31) and scored on 2023-01-01 → 2023-02-28, which holds the data center's 10 → 15 MW step.
- **The winner** has the lowest mean of its validation MAE and its backtest MAE.
- **2024 is scored once and never chooses** anything.
- **All numbers are MW**, over every forecast hour (24 per day).

## The trap

The data center grows every New Year (10 → 15 → 20 MW of servers), hidden inside the total demand.
So 2024's level was never seen in training:
- a model that predicts the **level** can only give back levels like the ones it learned from;
- a model that predicts the **change vs the same hour last week** needs only last week's level, which has the new data center in it from 8 January on.

## Choosing the winner (no 2024 data)

| Contestant | Validation MAE, Nov–Dec 2023 | Backtest MAE, Jan–Feb 2023 | Mean (picks the winner) | Trained |
| --- | --- | --- | --- | --- |
| `seasonal_naive` | 1.281 | 1.803 | 1.542 | nothing to learn, 0.0 s |
| `boosting_level` | 0.381 | 2.030 | 1.205 | 1218 trees, 13.3 s |
| `boosting_change` **(winner)** | 0.608 | 1.379 | 0.993 | 893 trees, 5.9 s |
| `mlp_level` | 0.427 | 1.929 | 1.178 | best epoch 18 of 58, 19.0 s |
| `mlp_change` | 0.429 | 1.656 | 1.043 | best epoch 23 of 63, 12.6 s |
| `lstm_level` | 0.518 | 4.462 | 2.490 | best epoch 51 of 91, 47.6 s |
| `lstm_change` | 0.586 | 2.987 | 1.786 | best epoch 60 of 100, 57.5 s |

## Test (2024): every metric

Error = forecast − actual. **Under-forecast** means the plant was asked for too little (the dangerous side).
Under-forecast MAE + over-forecast MAE = MAE.

| Contestant | MAE | RMSE | Bias | Under-forecast MAE | Over-forecast MAE | Worst under-forecast | MAE, 1-14 Jan 2024 | MAPE (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `seasonal_naive` | 1.33 | 1.94 | -0.12 | 0.73 | 0.61 | 10.06 | 3.37 | 5.6 |
| `boosting_level` | 1.63 | 1.98 | -1.51 | 1.57 | 0.06 | 7.28 | 1.85 | 6.4 |
| `boosting_change` | 0.69 | 0.98 | -0.16 | 0.43 | 0.27 | 5.59 | 0.81 | 2.8 |
| `mlp_level` | 1.28 | 1.47 | -1.18 | 1.23 | 0.05 | 6.67 | 1.95 | 5.1 |
| `mlp_change` | 0.55 | 0.83 | -0.20 | 0.38 | 0.17 | 7.55 | 1.12 | 2.3 |
| `lstm_level` | 3.52 | 3.65 | -3.52 | 3.52 | 0.00 | 8.91 | 3.80 | 14.1 |
| `lstm_change` | 0.90 | 1.19 | -0.71 | 0.81 | 0.10 | 7.08 | 1.99 | 3.7 |

### MAE per season, 2024 (MW)

| Contestant | winter | spring | summer | fall |
| --- | --- | --- | --- | --- |
| `seasonal_naive` | 1.58 | 1.39 | 0.97 | 1.40 |
| `boosting_level` | 1.40 | 1.42 | 2.11 | 1.61 |
| `boosting_change` | 0.70 | 0.73 | 0.71 | 0.64 |
| `mlp_level` | 1.50 | 1.28 | 1.21 | 1.11 |
| `mlp_change` | 0.65 | 0.57 | 0.47 | 0.52 |
| `lstm_level` | 3.67 | 3.50 | 3.67 | 3.24 |
| `lstm_change` | 1.10 | 0.83 | 0.75 | 0.93 |

## What the numbers say

- **Winner (validation + New Year backtest): `boosting_change`.** It is number 2 of 7 on 2024 (MAE 0.69 MW; the best 2024 MAE is `mlp_change` with 0.55 MW).
- **The validation months alone would have picked `boosting_level`**, number 6 of 7 on 2024 (MAE 1.63 MW): Nov–Dec 2023 holds no New Year step, the backtest does.
- **The worst single shortfall** for the winner was 5.59 MW, at 2024-12-07 13:00:00-06:00.
- **Change beats level on 2024.** 3 of 3 change models beat the seasonal naive (0.55–0.90 vs 1.33 MW). Every level model is biased low, by 1.18–3.52 MW: it asks the reactor for too little all year.
- **The January trap:** in 1–14 January 2024 the boosting models scored 1.85 MW (level) vs 0.81 MW (change). Over the whole of 2024 their bias was -1.51 vs -0.16 MW.
- **The first week (1–7 January) is special:** 'last week' is still 2023, so the seasonal naive misses by 5.83 MW on average. `boosting_change` misses by 1.06 MW. A change model can only beat that week by having learned, from its single training example (January 2023, through the day-of-year features), that a year starts with a jump. One example is thin evidence: it works here only because the data center really grows every January.

## Figures

![Summer week](figures/summer_week.png)

*The 2024 summer week with the highest nuclear need (from Monday 2024-08-19).*

![Winter week](figures/winter_week.png)

*The 2024 winter week with the coldest hour after mid-January (from Monday 2024-01-15).*

![January trap](figures/january_trap.png)

*The first two weeks of 2024: the level model stays at 2023's level, the change model catches up once last week is 2024.*

## Caveats

- **One seed per model.** Neural nets on ~660 training days vary from seed to seed; small MAE gaps between them may not be real.
- **The backtest holds one New Year (2023).** It caught the trap, but one step is a single example; a longer history would give more.
- **The weather forecasts are synthetic:** recorded weather plus a realistic error, sized on the city's side where the brain can't see it.
- **The city's demand is itself smooth model output** (ERCOT backcasts): real meters would be noisier, so real errors would be bigger.
