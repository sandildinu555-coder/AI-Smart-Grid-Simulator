"""Show two house tiles through one summer day and one winter day.

    python dream_city/electricity_use/show_house_tiles.py

For every hour of both days it checks that the 20 tiles add up to the town
(demand and solar) and that net = demand - solar, then saves
dream_city/electricity_use/figures/step2_tiles_summer_winter.png.
"""

import numpy as np
import pandas as pd

from dream_city.town_map.city_layout import load_city
from dream_city.time_and_sky.town_location import load_site
from dream_city.solar_panels.rooftop_solar import RooftopSolarFleet, weather_for_hour
from dream_city.city_engine import load_dataset, tile_hour
from dream_city.electricity_use.house_tiles import load_house_tiles, town_houses_kw
from dream_city.folders import ELECTRICITY_FIGURES, ROOT

FIGURE = ELECTRICITY_FIGURES / "step2_tiles_summer_winter.png"
DAYS = {"Summer: 8 June 2024 (clear)": "2024-06-08", "Winter: 16 January 2024 (freeze, clear)": "2024-01-16"}
DATASET_HOUSES = 2000          # dream_city/settings/dataset.yaml houses.count: the dataset's own count


def one_day(table, day, site, tiles, fleet):
    rows = table[table["date"] == day]
    town = town_houses_kw(rows["houses_kw"], DATASET_HOUSES, tiles.total_homes)
    hours = []
    for hour_utc, row in rows.iterrows():
        weather = weather_for_hour(site, hour_utc, row["solar_w_m2"], row["temp_c"], row["wind_m_s"])
        frame = tile_hour(tiles, fleet, weather, town[hour_utc])
        frame["hour"] = int(row["hour"])
        frame["town_kw"] = town[hour_utc]
        frame["fleet_kw"] = fleet.update(weather).total_ac_kw
        hours.append(frame.reset_index())
    return pd.concat(hours, ignore_index=True)


def main():
    site, city = load_site(), load_city()
    tiles = load_house_tiles(city)
    fleet = RooftopSolarFleet.from_city(city, dc_kw_per_home=tiles.panel_kw_per_home)
    table = load_dataset()
    days = {label: one_day(table, day, site, tiles, fleet) for label, day in DAYS.items()}

    # The checks: every hour, the tiles rebuild the town.
    worst_demand = worst_solar = worst_net = 0.0
    for frame in days.values():
        by_hour = frame.groupby("hour").agg(demand=("demand_kw", "sum"), town=("town_kw", "first"),
                                            solar=("solar_kw", "sum"), fleet=("fleet_kw", "first"))
        worst_demand = max(worst_demand, (by_hour["demand"] - by_hour["town"]).abs().max())
        worst_solar = max(worst_solar, (by_hour["solar"] - by_hour["fleet"]).abs().max())
        worst_net = max(worst_net, (frame["net_kw"] - frame["demand_kw"] + frame["solar_kw"]).abs().max())
    print(f"Tiles vs town, worst hour of both days: demand {worst_demand:.2e} kW, "
          f"solar {worst_solar:.2e} kW, net {worst_net:.2e} kW")
    assert worst_demand < 1e-6 and worst_solar < 1e-6 and worst_net < 1e-9

    big = tiles.ids[int(np.argmax(tiles.size_factors))]
    small = tiles.ids[int(np.argmin(tiles.size_factors))]
    for label, frame in days.items():
        for tile in (big, small):
            part = frame[frame["tile"] == tile]
            print(f"{label[:6]} {tile}: demand {part['demand_kw'].sum():.0f} kWh, "
                  f"solar {part['solar_kw'].sum():.0f} kWh, net {part['net_kw'].sum():+.0f} kWh "
                  f"(min net {part['net_kw'].min():+.0f} kW at {int(part.loc[part['net_kw'].idxmin(), 'hour'])}:00)")
    plot(days, tiles, big, small)


def plot(days, tiles, big, small):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
    COLOURS = {"demand_kw": "#2a78d6", "solar_kw": "#eb6834", "net_kw": "#1baf7a"}
    NAMES = {"demand_kw": "Demand", "solar_kw": "Rooftop solar", "net_kw": "Net load (demand - solar)"}
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9})

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    index = {tile: i for i, tile in enumerate(tiles.ids)}
    for row, (label, frame) in enumerate(days.items()):
        for col, tile in enumerate((big, small)):
            ax = axes[row, col]
            part = frame[frame["tile"] == tile].sort_values("hour")
            for column, colour in COLOURS.items():
                ax.plot(part["hour"] + 0.5, part[column], color=colour, linewidth=1.6, label=NAMES[column])
            ax.axhline(0, color=AXIS, linewidth=0.8)
            i = index[tile]
            ax.set_title(f"{label}\n{tile}: size factor {tiles.size_factors[i]:.2f}, "
                         f"{tiles.panel_kw_per_home[i]:.1f} kW of panels per home",
                         loc="left", color=INK_2, fontsize=9)
            ax.set_facecolor(SURFACE)
            ax.grid(axis="y", color=GRID, linewidth=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(AXIS)
            ax.tick_params(colors=MUTED, labelcolor=INK_2, length=3)
            ax.set_xticks(range(0, 25, 3))
    for ax in axes[1]:
        ax.set_xlabel("Local hour (Houston)", color=INK_2)
    for ax in axes[:, 0]:
        ax.set_ylabel("kW (100 homes)", color=INK_2)
    axes[0, 1].legend(frameon=False, labelcolor=INK_2, loc="upper left")
    fig.suptitle("Two Dream City house tiles: demand, rooftop solar and net load (negative = exporting)",
                 x=0.06, ha="left", color=INK)
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    print(f"saved {FIGURE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
