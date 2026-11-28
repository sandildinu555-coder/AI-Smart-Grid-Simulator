# Dream City: hourly weather and electricity use for a 2,000-house Houston suburb, 2022–2024

One row per hour from **2022-01-01 00:00 to 2024-12-31 23:00 Houston time**: 26,304 rows, with no missing hours and no repeated hours.
**Train on 2022–2023, test on 2024.** Nothing fitted in the build looks at 2024 (see *Train/test split*).
Dream City is a made-up suburb of Houston, Texas, with 2,000 houses plus a hospital, a police station, a school, a town hall, a strip mall and an AI data center.

- **Weather is real:** NASA POWER estimates for the Houston grid cell.
- **Demand shapes are real:** ERCOT's published load profiles for the Houston (COAST) weather zone.
- **The size is ours:** we scaled the profiles to the town.
- **The data center is calculated, not measured:** a physics formula of the temperature (see *5. Data center*).

| | |
| --- | --- |
| File | `dream_city/data_to_train_the_city/clean_dataset/dream_city_hourly_2022_2024.csv`, 4.1 MB, 19 columns. Not in git: rebuild it, see below |
| Place | Houston, TX (29.76° N, 95.37° W), ERCOT COAST weather zone |
| Period (Houston time) | 2022-01-01 00:00 CST to 2024-12-31 23:00 CST: three whole calendar years |
| Period (UTC) | 2022-01-01 06:00 to 2025-01-01 05:00 |
| Split | train 2022-01-01 to 2023-12-31 (17,520 hours); test 2024-01-01 to 2024-12-31 (8,784 hours) |
| Time rule | Each timestamp is the **start** of its hour. The values describe that whole hour |
| Power rule | kW = average power over the hour, which is the same number as the kWh used in it |
| Built by | `dream_city/data_to_train_the_city/build_dataset.py`, with settings in `dream_city/settings/dataset.yaml` (and the site in `dream_city/settings/city.yaml`) |

Rebuild the CSV with one command from the project folder (the first run downloads about 125 MB into `dream_city/data_to_train_the_city/raw_downloads/` and takes about 5 minutes; later runs take about 30 seconds):

```
python dream_city/data_to_train_the_city/build_dataset.py
```

## Columns

**Where each value comes from:**
- **Real (NASA):** NASA POWER estimates of the actual weather.
- **ERCOT × scale:** the shape is ERCOT's published profile; the size is our town's.
- **Derived:** computed from the timestamp.
- **Calculated:** a formula of other columns (no measurement behind it).

| # | Column | Type | Unit | Meaning | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | `timestamp_utc` | datetime | | Start of the hour, UTC, e.g. `2022-01-01 06:00:00+00:00` (the first row) | Derived |
| 2 | `local_time` | datetime + offset | | The same moment in Houston time, with its offset: `-06:00` CST, `-05:00` CDT | Derived |
| 3 | `date` | text | | Local date, `YYYY-MM-DD` | Derived |
| 4 | `hour` | int | | Local clock hour, 0–23. Hour 2 is missing on spring-forward days, and hour 1 appears twice on fall-back days | Derived |
| 5 | `day_of_year` | int | | Local day of the year, 1–366 | Derived |
| 6 | `day_of_week` | int | | 0 = Monday … 6 = Sunday (local) | Derived |
| 7 | `is_weekend` | bool | | `True` on Saturday and Sunday (local) | Derived |
| 8 | `season` | text | | Meteorological season of the local month: `winter` (Dec–Feb), `spring` (Mar–May), `summer` (Jun–Aug), `fall` (Sep–Nov) | Derived |
| 9 | `temp_c` | float | °C | Air temperature at 2 m (NASA `T2M`) | Real (NASA) |
| 10 | `humidity_pct` | float | % | Relative humidity at 2 m (`RH2M`) | Real (NASA) |
| 11 | `precip_mm` | float | mm | Rain or snow (as water) during the hour (`PRECTOTCORR`, bias-corrected) | Real (NASA) |
| 12 | `cloud_pct` | float | % | Cloud amount (`CLOUD_AMT`) | Real (NASA) |
| 13 | `solar_w_m2` | float | W/m² | Average sunlight on flat ground over the hour, i.e. global horizontal irradiance (`ALLSKY_SFC_SW_DWN`). NASA reports Wh/m² per hour, which is the same number | Real (NASA) |
| 14 | `wind_m_s` | float | m/s | Wind speed at 10 m (`WS10M`) | Real (NASA) |
| 15 | `houses_kw` | float | kW | Electricity used by the 2,000 houses (no rooftop solar) | ERCOT × scale |
| 16 | `business_kw` | float | kW | Electricity used by the five facilities | ERCOT × scale |
| 17 | `town_kw` | float | kW | The town without its data center: `houses_kw + business_kw`. (Before the data center was added, this column was called `total_kw`.) | ERCOT × scale |
| 18 | `data_center_kw` | float | kW | Electricity used by the AI data center: its servers (IT) plus cooling, fans, power losses and lights. **Calculated, not measured**: a formula of `temp_c` and the year's server capacity (10 MW in 2022, 15 MW in 2023, 20 MW in 2024) | Calculated |
| 19 | `total_kw` | float | kW | Everything the town uses: `town_kw + data_center_kw` | Calculated |

Loading it in pandas: the local offsets change with daylight saving, so parse `local_time` through UTC.

```python
import pandas as pd

df = pd.read_csv("dream_city/data_to_train_the_city/clean_dataset/dream_city_hourly_2022_2024.csv", parse_dates=["timestamp_utc"])
df["local_time"] = pd.to_datetime(df["local_time"], utc=True).dt.tz_convert("America/Chicago")

train = df[df["date"] <= "2023-12-31"]     # 17,520 rows
test = df[df["date"] >= "2024-01-01"]      #  8,784 rows (2024 is a leap year)
```

### Train/test split

| | Dates (Houston time) | Hours | Use |
| --- | --- | --- | --- |
| Train | 2022-01-01 to 2023-12-31 | 17,520 | fit models, and pick settings on 2022 vs 2023 |
| Test | 2024-01-01 to 2024-12-31 | 8,784 | judge the final model once |

Each split covers all four seasons.

**No 2024 data leaks into anything the build fits.** Four numbers are fitted from data, and all four use the train dates only:

| Fitted number | Fitted on |
| --- | --- |
| The houses' scale constant *k* | train hours |
| Each facility's scale constant | train hours |
| The RESLOWR/RESHIWR mix | the 21 ERCOT count snapshots dated in 2022–2023 |
| The Houston weather factor behind the houses' yearly target | 2022–2023 degree days |

Before this rule, the build fitted them on all three years. One of them visibly leaked: the weather factor was 1.0166 with 2024 (Houston's hottest year on record) included, and is 1.0069 without it.

Because the constants are fitted on 2022–23 and only *applied* to 2024, the test year shows its own real difference. For example, 2024 houses use 2.2 % less than the training average.

### Summary

| Column | Min | Mean | Max | Notes |
| --- | --- | --- | --- | --- |
| `temp_c` | −8.83 | 21.80 | 44.65 | Low: Winter Storm Elliott, 23 Dec 2022 05:00. High: 27 Aug 2023 15:00. See *Known limits* |
| `humidity_pct` | 12.7 | 72.5 | 100 | |
| `precip_mm` | 0 | 0.12 | 10.9 | 817 mm in 2022, 883 mm in 2023 (drought), 1,379 mm in 2024 |
| `cloud_pct` | 0 | 50.3 | 100 | |
| `solar_w_m2` | 0 | 197 | 1,021 | Exactly 0 in all 11,995 hours when the sun is below the horizon |
| `wind_m_s` | 0.04 | 3.27 | 15.0 | Max: Hurricane Beryl, 8 Jul 2024 06:00 |
| `houses_kw` | 793 | 3,138 | 9,981 | 0.40 to 4.99 kW per house. 13,847 kWh per house per year in the train years |
| `business_kw` | 425 | 721 | 1,220 | |
| `town_kw` | 1,237 | 3,859 | 11,038 | Peak 27 Aug 2023 17:00, during Houston's record heat |
| `data_center_kw` | 10,900 | 17,365 | 25,558 | 10,900 = 10 MW of servers in free cooling (PUE 1.09). Steps up each New Year with the server capacity. Peak 21 Aug 2024 15:00 |
| `total_kw` | 12,183 | 21,224 | 35,263 | The data center is 75 % (2022) to 86 % (2024) of everything the town uses. Peak 20 Aug 2024 17:00 |

## How it was built

### 1. Weather: NASA POWER, hourly, UTC

- The build sends one request per UTC year to the [POWER hourly API](https://power.larc.nasa.gov/docs/services/api/temporal/hourly/), with `time-standard=UTC` and `community=RE`. Houston's 2024 ends at 06:00 UTC on 1 January 2025, so the last request is that single day.
- NASA labels each hour by its start, and its values are averages over that hour.
- The sources behind it:
  - **MERRA-2 reanalysis** (a weather model fitted to observations, on a ½° × ⅝° grid, about 50 km): temperature, humidity, rain and wind.
  - **CERES SYN1deg** (satellite, 1° grid, about 100 km): sunlight and cloud.
- The build checks the units NASA reports, and stops if they change.

### 2. Load: ERCOT backcasted load profiles, COAST zone

- [ERCOT](https://www.ercot.com/mktinfo/loadprofile/alp) publishes one workbook per year.
- Each row is one profile (e.g. `RESLOWR_COAST`) on one local day. It gives **kWh in each 15-minute interval** (`int_kWh1` … `int_kWh100`) for one average premise of that type.
- These "backcasted" profiles are what ERCOT's settlement models compute from each day's **observed** weather.
- Three workbooks are read, 2022 to 2024. Because the period is whole Houston-time years, ERCOT's local days line up exactly with the dataset: day one starts at the first row.

**Daylight saving.** ERCOT numbers a day's quarter-hours in the order they really happen, starting at local midnight:

| Day | Quarter-hours | Why |
| --- | --- | --- |
| Normal day | 96 | 24 hours |
| March (spring forward) | 92 | 02:00–03:00 never happens |
| November (fall back) | 100 | 01:00–02:00 happens twice |

- The build never reads ERCOT's clock times. Interval *k* starts at local midnight (converted to UTC) + (*k* − 1) × 15 minutes.
- Midnight itself is never skipped or repeated, because US clocks change at 2 a.m.
- In UTC nothing is missing or doubled: the March day is simply 23 hours long and the November day 25.
- A check confirms ERCOT gives exactly 92 values on all three March days and 100 on all three November days.

**From 15-minute kWh to hourly kW.**
- The kWh used in an hour is the **sum** of its four 15-minute values. kWh used in one hour ÷ 1 h = average kW over the hour.
- Averaging the four values instead would give a quarter of the true kW.
- Central time is a whole number of hours from UTC, so every UTC hour holds exactly four intervals.

### 3. Houses: 2,000 average COAST homes

ERCOT has two residential profiles:
- **RESLOWR**: low winter ratio, meaning little electric heating.
- **RESHIWR**: high winter ratio, meaning electric heating.

The average COAST home is a blend weighted by how many COAST homes ERCOT assigns to each. The shares are the mean of the 21 ERCOT "Profile Type Counts" snapshots dated in the train years, 2022-01-03 to 2023-12-07:

| Profile | Share of COAST homes |
| --- | --- |
| RESLOWR | 72.2 % |
| RESHIWR | 27.8 % |

The blend sets each house's **shape**. Its yearly **level** comes from EIA, the same way the facilities get theirs from CBECS:

`houses_kw` = 2,000 × *k* × (0.722 × RESLOWR + 0.278 × RESHIWR)

*k* is one constant that makes a house's **2022–2023** average equal **13,847 kWh a year** (`kwh_per_house_year` in the config). That target is:
- EIA's Texas average of 1,146 kWh a month, i.e. 13,752 kWh a year ([EIA table 5A, 2023](https://www.eia.gov/electricity/sales_revenue_price/pdf/table_5A.pdf));
- × 1.0069 for Houston's weather compared with Dallas–Fort Worth's, fitted on 2022–2023 (see *Validation*, check 1).

Why not use ERCOT's own level?
- ERCOT only uses its profiles for their shape when settling bills, so their level isn't a measured average.
- Unscaled, they give about 16,000 kWh a year, 17 % above EIA. Weather explains only a small part of that gap.

Results:
- One house uses **13,882 and 13,812 kWh** in the train years 2022 and 2023.
- In the test year 2024 it uses **13,578 kWh**. 2024 is a leap year with 8,784 hours; on a 365-day basis that's 13,541.
- The real difference between years survives, because one constant covers all three.

The profiles for homes with rooftop PV, wind or other generation are not used. This dataset is gross use; solar can be modelled from `solar_w_m2`.

### 4. Facilities: ERCOT shape, CBECS size

ERCOT has no hospital or school profile. It only has business classes grouped by **load factor** (average ÷ peak). So each facility gets:
- its **shape** from the closest ERCOT COAST class;
- its **size** from the [EIA CBECS 2018](https://www.eia.gov/consumption/commercial/data/2018/ce/pdf/c22.pdf) table C22: mean electricity use per ft² for that building type, × a floor area that fits a 2,000-home suburb.

One constant per facility makes its **2022–2023** average equal to floor area × kWh/ft²/yr ÷ 8,760 h. The same constant is applied to 2024, so real differences between years survive.

| Facility | Floor area | CBECS 2018 category | kWh/ft²/yr | MWh/yr | Average kW (train / test) | Peak kW | ERCOT shape |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Hospital (~50 beds) | 100,000 ft² | Inpatient health care | 28.8 | 2,880 | 328.8 / 329.3 | 444 | BUSHILF: load factor > 0.6, runs 24/7 |
| Police station | 10,000 ft² | Fire or police station | 12.8 | 128 | 14.6 / 14.6 | 20 | BUSHILF |
| Elementary school (~600 pupils) | 70,000 ft² | Elementary school | 8.4 | 588 | 67.1 / 66.2 | 171 | BUSLOLF: < 0.4, weekday daytime |
| Town hall | 20,000 ft² | Government office | 12.8 | 256 | 29.2 / 29.1 | 56 | BUSMEDLF: 0.4–0.6 |
| Mall (strip center) | 120,000 ft² | Strip shopping center | 20.6 | 2,472 | 282.2 / 280.6 | 544 | BUSMEDLF |
| **All five** | | | | **6,324** | **721.9 / 719.8** | 1,220 (together) | |

Change any size in `dream_city/settings/dataset.yaml` and rebuild.

### 5. Data center: a formula, not a measurement
`data_center_kw` is **calculated** from the hour's `temp_c` and the server (IT) capacity of that Houston calendar year, by `dream_city/electricity_use/data_center_power.py`. Every number is in `dream_city/settings/city.yaml` (`data_center:`).

- **Servers (IT):** full capacity all year, 24/7: 10 MW in 2022, 15 MW in 2023, 20 MW in 2024.
- **Cooling** = IT ÷ COP. COP is how many kW of heat the chillers move per kW of electricity.
  - The chillers make 18 °C water.
  - The outdoor air reaching their condensers is 5 °C hotter than `temp_c`.
  - COP = 0.5 × (18 + 273.15) ÷ (`temp_c` + 5 − 18): half the ideal (Carnot) value.
  - When `temp_c` + 5 ≤ 18 °C, the chillers rest: free cooling, 0 kW.
- **Overheads:** fans 3 %, UPS and transformer losses 5 %, lights and offices 1 % of IT.
- **PUE** = `data_center_kw` ÷ IT: 1.09 in free cooling, up to 1.31 in the hottest hour. The yearly average is 1.16.

Example: the first row (21.86 °C, 10 MW of servers) gives a COP of 16.4, so cooling is 609 kW and `data_center_kw` = 10,000 + 609 + 300 + 500 + 100 = 11,508.62 kW.

### 6. Gaps

| Data | Rule |
| --- | --- |
| Weather | Holes of up to 6 hours: straight line in time |
| Sunlight | Holes of up to 6 hours: fill the *clear-sky index* (actual ÷ pvlib clear sky), so a hole at dawn follows the sun up and a hole at night stays 0 |
| ERCOT | Holes of up to 1 hour of 15-minute data: straight line in time |
| Anything longer, or at either end | The build stops; nothing is invented |

The build prints how many values it filled per column. For 2022–2024 nothing needed filling: NASA returned all 26,304 hours with no −999 fill values, and ERCOT had every interval.

If a hole ever sat on the train/test boundary (31 Dec 2023 / 1 Jan 2024), the straight line would borrow one value from the other side. It's a tiny leak, but it is one; for now there is nothing to fill.

### 7. Checks (the build stops if any fails)

All 22 pass:

- **Rows and hours**
  - Exactly 26,304 rows, from 2022-01-01 00:00 to 2024-12-31 23:00 Houston time.
  - No hour missing or repeated; no blank values.
  - 1,096 complete local days.
- **Value ranges**
  - −20…45 °C, humidity 0…100 %, rain 0…150 mm, cloud 0…100 %, sunlight 0…1,200 W/m², wind 0…50 m/s.
  - 0.1…10 kW per house.
  - A house uses its target kWh per year **in the train years** (the target itself must be within 9,000…20,000).
- **Totals**
  - `business_kw` averages its CBECS target **in the train years**. The test year is printed beside it, not forced.
  - `town_kw` = `houses_kw + business_kw`.
  - `data_center_kw` matches its formula: no blanks, PUE between 1.09 and 2.
  - `total_kw` = `town_kw + data_center_kw`.
- **Daylight saving**
  - ERCOT gives exactly 92 or 100 values on the six clock-change days.
  - The output has 23-hour local days on 2022-03-13, 2023-03-12 and 2024-03-10, and 25-hour days on 2022-11-06, 2023-11-05 and 2024-11-03.
- **Sunlight vs the sun**
  - `solar_w_m2` is 0 whenever pvlib says the sun is down for the whole hour.
  - NASA's sunlight lines up with pvlib's clear sky best at a 0-minute shift: correlation 0.926, against 0.913 at −30 min, 0.915 at +30 min, and 0.875 and 0.879 at ∓60 min. That confirms NASA's hour-start labels.

## Figures

Each figure is the 7 days around an extreme hour, in local time.

![25–31 July 2023](figures/dream_city_week_july.png)

![13–19 January 2024](figures/dream_city_week_january.png)

What the figures show:
- **Summer:** demand follows temperature with a lag, peaking in the late afternoon and evening when air conditioners have the most heat to remove.
- **Winter freeze:** the morning and evening heating peaks show up, from the electrically heated share of homes.

## Validation against real-world benchmarks

`python dream_city/data_to_train_the_city/validate_dataset.py` reruns every check here. The benchmarks are cached in `dream_city/data_to_train_the_city/raw_downloads/benchmarks/`.

**Result: 6 of 6 graded checks pass.** Check 3b is reported without a pass mark, for the reason given in its row.

| # | Check | Dream City | Real benchmark | Source | Result |
| --- | --- | --- | --- | --- | --- |
| 1 | Electricity per house per year | **13,847 kWh** in the train years (2022 13,882 · 2023 13,812); test year 2024 13,578 | 13,752 kWh Texas average home (1,146 kWh/month, 2023) × Houston weather factor 1.0069 (fitted on 2022–23) = **13,847** | [EIA table 5A](https://www.eia.gov/electricity/sales_revenue_price/pdf/table_5A.pdf) and NOAA degree days | PASS, but by construction (the level is set from EIA); the test is the recomputed weather factor, see below |
| 2 | Summer ÷ winter average demand | houses **2.24×**, total 2.05× | ERCOT Coast zone **1.43×** | [ERCOT hourly load archive](https://www.ercot.com/gridinfo/load/load_hist) | PASS: homes swing more than a zone full of flat industry, as they should |
| 3a | Peak hours (local) | houses **18:00–19:00**; facilities on weekdays **15:00–16:00** | homes peak in the evening (16–21 h), businesses in working hours (9–17 h) | ERCOT hourly load archive (zone shape) | PASS |
| 3b | Hourly correlation of `town_kw` with the real Coast zone | **r = 0.938** (26,304 hours); daily means r = 0.956; shape within each day r = 0.923 | — | ERCOT hourly load archive | Reported, not graded: partly built in (see below) |
| 4 | Facilities: kWh/ft²/yr, weekday ÷ weekend | hospital 28.8, 1.02 · police 12.8, 1.02 · school 8.4, **1.47** · town hall 12.8, 1.17 · mall 20.6, 1.17 | CBECS 2018 means: 28.8 / 12.8 / 8.4 / 12.8 / 20.6. The school and offices should drop more at weekends than the 24/7 hospital | [EIA CBECS 2018, table C22](https://www.eia.gov/consumption/commercial/data/2018/ce/pdf/c22.pdf) | PASS, with a caveat (see below) |
| 5 | Yearly mean temperature and rain | 2022: 21.3 °C, 817 mm · 2023: 22.2 °C, 883 mm · 2024: 21.9 °C, 1,379 mm | Houston Bush Airport (IAH): 21.6 °C, 1,049 mm · 22.6 °C, 1,060 mm · 22.8 °C, 1,503 mm | NWS station data through [NOAA ACIS](https://data.rcc-acis.org), the database behind NWS NOWData | PASS: temperature −0.2 to −0.9 °C (limit ±1 °C); rain −22 %, −17 %, −8 % (limit ±25 %) |
| 6 | Sunlight on flat ground per year | **1,729 kWh/m²** (2022 1,801 · 2023 1,731 · 2024 1,656) | **1,756 kWh/m²**: NREL NSRDB, 2005–2015 average (range 1,670–1,887) | NREL NSRDB via [EU JRC PVGIS](https://re.jrc.ec.europa.eu/pvg_tools/) (`PVGIS-NSRDB`) | PASS: −1.5 % (limit ±10 %) |

### Why each check, and how to defend it

**1. How much electricity should a house use?**

**Why this check:** ERCOT only uses its profiles for their *shape* when settling bills, so their absolute level isn't guaranteed.

**History:**
- Unscaled, ERCOT's blend gave **16,022 kWh** a year, 17 % above EIA's Texas average.
- I tested whether Houston's air conditioning explains that. It explains only about 12 % of the gap.
- So the level now comes from EIA, adjusted for Houston's weather: **13,847 kWh**. That is the same approach the facilities use with CBECS.

**How the weather factor is computed (train years 2022–2023 only):**
1. Fit one house's daily kWh against degree days from its own temperatures. Result: 19.3 kWh/day base, + 1.69 kWh per cooling degree day, + 0.45 kWh per heating degree day. Cooling is 46 % of its yearly use.
2. Run that same house with Dallas–Fort Worth's weather, Texas's biggest metro, using NOAA degree days for 2022–23.
   - Houston has 3,774 cooling degree days a year vs DFW's 3,527.
   - But it has only 1,238 heating degree days vs DFW's 1,957.
3. The ratio is **1.0069**. Houston's hotter summers are almost exactly cancelled by its milder winters.

**A leak this check caught:**
- The first version fitted this factor on 2022–**2024** and got 1.0166, a target of 13,980.
- 2024 was Houston's hottest year on record, so including it inflated the factor.
- The check's old 1 % tolerance still said PASS (13,980 is 0.96 % above 13,847). It is now 0.1 %, which this calculation always meets, since the config value is the same number rounded to a whole kWh.

**What "PASS" means now:**
- Matching 13,847 is by construction. Say so in an interview.
- What the check really guards: it recomputes the weather factor from the training data and fails if the configured target drifts more than 0.1 % from it.
- The factor is a ratio, so it doesn't depend on the houses' scale.

**Why the original gap was mostly not weather:**
- ERCOT's profile represents its average premise of that type, and its level isn't a measured average.
- EIA's figure is total residential sales ÷ every residential account in Texas, including small apartments.

**Limit:** Dallas stands in for "the Texas average climate". A population-weighted mix of Texas metros would be more exact.

**2. Seasons.**
- A home's summer/winter swing is mostly air conditioning.
- A whole weather zone mixes homes with refineries and chemical plants that run flat all year, so the zone should swing less.
- A ratio *below* the zone's would have meant we lost the weather response.

**3. Daily shape and correlation.**
- **Peak hours:** homes peak at 18–19 h, when people are home and the house has soaked up the day's heat. Businesses peak in mid-afternoon while open.
- **r = 0.94 is high, but don't oversell it.** Our load *is* ERCOT's Coast profiles, driven by the same weather that drives the real zone load, so a high correlation is partly built in.
  - What it does prove: the build kept the timing right, through the UTC join, the daylight saving handling and the 15-minute sums. A one-hour slip or the wrong DST rule would visibly lower r.
  - The shape-only r of 0.92 shows the hour-by-hour pattern agrees, not just the seasons.
- **Fair resume sentence:** "The Dream City load tracks real ERCOT Coast zone load (hourly r = 0.94)."
- **Overclaim:** "independently reproduces the Houston grid."
- **Bonus finding:** the real zone load collapses on 8 July 2024, from about 16,000 MW to 9,258 MW, and takes a week to recover, as Hurricane Beryl's outages hit. Ours doesn't, which confirms the outage limit below.

**4. Facilities.**
- kWh/ft² matches CBECS *by construction*: we scaled to it. That part only proves the arithmetic; say so if asked.
- The real test is weekday ÷ weekend. The 24/7 hospital and police are flat (1.02); the school (1.47) and the offices and mall (1.17) drop at weekends.
- **Caveat:** a real school is nearly empty at weekends, so a ratio of 2–3× would be typical. Ours is muted because ERCOT's low-load-factor class averages many kinds of businesses.
- **Possible fix (not applied):** a simple school-hours and term-time schedule on top of the ERCOT shape.

**5. Weather.**
- The cell runs 0.2–0.9 °C cooler than the airport over a year, even though it peaks hotter on the worst afternoons. Rain is low in the drought years 2022–23.
- Both make sense: a ~50 km reanalysis cell smears thunderstorms, and its centre lies northwest of the airport.

**6. Sunlight.**
- Different satellites (CERES at 1° vs NSRDB at 4 km) and different years, yet within 2 %. So `solar_w_m2` can be trusted for PV modelling at yearly scale.
- NREL's own servers aren't reachable from this network, so the NSRDB numbers come through the EU's PVGIS service, which serves that database.

![Average day vs ERCOT Coast](figures/validation_daily_shape.png)

![Daily demand vs ERCOT Coast](figures/validation_daily_means.png)

## Known limits

- **Weather is a grid-cell estimate, not a thermometer.**
  - On the hottest days the cell runs warm. Houston's Bush Airport tied its all-time record of 109 °F (42.8 °C) on 24 and 27 Aug 2023 ([NWS](https://www.weather.gov/media/hgx/climate/summary/Aug_2023_Regional_Climate_Summary.pdf)). Those are the same two days this dataset peaks, but it reaches 44.65 °C, about 1.9 °C higher.
  - Rain is averaged over a ~50 km cell: the wettest hour is 10.9 mm, while storms at one spot can drop much more.
  - Wind is an hourly mean at 10 m over that same cell: Hurricane Beryl reads 15 m/s.
- **ERCOT's profiles are model outputs driven by the weather, not meter readings.**
  - They show how much an average premise would use, not whether it had power.
  - Hurricane Beryl (8 Jul 2024) cut power to more than 2 million Houston-area customers, some for over a week. Here `houses_kw` only dips on the cool, rainy 8 July and is back to normal on 9 July. ERCOT's real Coast zone load fell from about 16,000 MW to 9,258 MW that day (see *Validation*).
- **The business shapes are generic.** Each one is the average of thousands of businesses in a load-factor class, so the school has no summer holiday and the mall has no exact opening hours.
- **CBECS intensities are US averages from 2018**, not Houston-specific. The weather-driven shape carries the Houston climate; CBECS only sets each facility's yearly total.
- **No holiday column.** Holidays such as Christmas affect demand but aren't flagged.
- **The data center is a formula with a flat server load.** Its servers run at full capacity every hour (no busy or quiet hours, no shifted training jobs), and its chillers follow an idealised COP that is optimistic just above the free-cooling line. It is not ERCOT data: validation compares `town_kw`, not `total_kw`, with ERCOT's real load.
- **No rooftop solar in the data.** `houses_kw` is what the houses use; the Virtual City Engine adds each tile's rooftop solar on top (net load = demand - solar).
- **Our "demand" is itself a model output.** `houses_kw` and `business_kw` come from ERCOT's settlement models, run on observed weather. They are smoother and more weather-driven than metered load (no holidays, outages or behaviour noise). A model trained to predict them from weather will look more accurate than it would on a real town's meters.

## Sources

- **NASA POWER**
  - Data: hourly API v2.10, point 29.76° N, 95.37° W.
  - The POWER project asks users to acknowledge it with this sentence: "These data were obtained from the NASA Langley Research Center (LaRC) POWER Project funded through the NASA Earth Science/Applied Science Program."
- **ERCOT**
  - Data: [Backcasted (Actual) Load Profiles](https://www.ercot.com/mktinfo/loadprofile/alp), 2022–2024.
  - [Profile Type Counts](https://www.ercot.com/files/docs/2021/10/21/Profile_Type_Counts.zip).
  - Profile definitions and the ZIP-to-zone map: [Load Profiling Guide, Appendix D](https://www.ercot.com/files/docs/2024/04/30/Appendix_D_Profile_Decision_Tree_050124.xlsx).
  - File layout: [File Layouts of Published Load Profiles](https://www.ercot.com/files/docs/2011/08/29/fileformatsloadprofiles.xls). The 2021–2024 files are now `.xlsx` workbooks with one sheet per month, but keep the same columns.
- **EIA**
  - [Commercial Buildings Energy Consumption Survey 2018, table C22](https://www.eia.gov/consumption/commercial/data/2018/ce/pdf/c22.pdf).
- **Clear sky for the checks:** pvlib's Ineichen model with the Linke turbidity climatology.

Before publishing this dataset (e.g. on Kaggle), read each source's terms of use.

## Files

```
dream_city/settings/dataset.yaml             period, split, houses and facility sizes (the site is in dream_city/settings/city.yaml)
dream_city/data_to_train_the_city/build_dataset.py        the whole build: python dream_city/data_to_train_the_city/build_dataset.py [--refresh]
dream_city/data_to_train_the_city/validate_dataset.py     the six benchmark checks: python dream_city/data_to_train_the_city/validate_dataset.py
dream_city/tests/test_build_dataset.py  offline tests: daylight saving, units, NASA parsing, gaps, scaling
dream_city/data_to_train_the_city/raw_downloads/              downloads, cached ERCOT extracts and benchmarks (git-ignored)
dream_city/data_to_train_the_city/clean_dataset/        the CSV (git-ignored)
dream_city/data_to_train_the_city/figures/          the two week plots and the two validation plots
```
