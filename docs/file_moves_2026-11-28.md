# Where every file went: the reorganization of 2026-11-28

On 28 November 2026 the project was reorganized into three parts: `dream_city/` (the virtual town, the
test world), `smart_grid_ai/` (the AI) and `bridge/` (everything that connects them). Only places, names and
addresses changed; the code does exactly what it did before. The reason is in `docs/decisions.md`
(entry "Reorganized into dream_city / smart_grid_ai / bridge").

Use this page to find a file an older note talks about: `docs/decisions.md`, `docs/learning_log.md` and old
commits still use the old paths.

Short version:

| Old folder | New place |
| --- | --- |
| `src/smart_grid/core/` | split: `dream_city/time_and_sky/`, `dream_city/town_map/`, `dream_city/weather/live_weather.py`, `bridge/city_ai_messages.py` |
| `src/smart_grid/virtual_city_engine/` | `dream_city/` (`city_engine.py`, `run_modes.py`), `dream_city/weather/`, `dream_city/electricity_use/` |
| `src/smart_grid/solar/` | `dream_city/solar_panels/` |
| `src/smart_grid/grid_assets/` | `dream_city/power_equipment/` |
| `src/smart_grid/grid_brain/` | `smart_grid_ai/` |
| `src/smart_grid/control_room/` | `bridge/control_room/` |
| `ui/` | `dream_city/city_drawing/` (the town) and `bridge/screens/` (the grid's screens) |
| `config/` | `dream_city/settings/` (city, dataset, solar), `smart_grid_ai/settings/` (brain), `bridge/settings/` (grid) |
| `scripts/` | next to what each one builds (see the table below) |
| `tests/` | `dream_city/tests/`, `smart_grid_ai/tests/`, `bridge/tests/` |
| `data_for_city/` | `dream_city/data_to_train_the_city/` (`raw/` -> `raw_downloads/`, `processed/` -> `clean_dataset/`) |
| `data_for_brain/` | `smart_grid_ai/data_for_the_ai/` |
| `models/` | each model's own `trained_model/` folder |
| `docs/figures/`, `docs/brain_logs/`, `docs/*_report.md` | next to the code that makes them |

## Code

The old `__init__.py` files went to the folder that fits them best and got a new docstring (a map of the folder). `src/smart_grid/__init__.py` (one line) was replaced by the three parts' own `__init__.py` files. New files with no old place: the three `folders.py` and the other `__init__.py` files.

| Old place | New place |
| --- | --- |
| `scripts/build_dataset.py` | `dream_city/data_to_train_the_city/build_dataset.py` |
| `scripts/export_meter_log.py` | `bridge/export_meter_log.py` |
| `scripts/run_brain_scenarios.py` | `bridge/run_stress_tests.py` |
| `scripts/show_tiles.py` | `dream_city/electricity_use/show_house_tiles.py` |
| `scripts/size_grid.py` | `bridge/size_equipment.py` |
| `scripts/train_demand.py` | `dream_city/electricity_use/train_electricity_demand_mlp.py` |
| `scripts/train_forecaster.py` | `smart_grid_ai/nuclear_forecaster/train_nuclear_forecaster.py` |
| `scripts/train_weather.py` | `dream_city/weather/train_weather_lstm.py` |
| `scripts/validate_dataset.py` | `dream_city/data_to_train_the_city/validate_dataset.py` |
| `src/smart_grid/control_room/__init__.py` | `bridge/control_room/__init__.py` |
| `src/smart_grid/control_room/brain_feed.py` | `bridge/control_room/ai_data_feed.py` |
| `src/smart_grid/control_room/city_signal.py` | `bridge/control_room/city_meters.py` |
| `src/smart_grid/control_room/grid_report.py` | `bridge/control_room/grid_report.py` |
| `src/smart_grid/control_room/live_grid.py` | `bridge/control_room/live_grid.py` |
| `src/smart_grid/control_room/what_if.py` | `bridge/control_room/what_if.py` |
| `src/smart_grid/core/__init__.py` | `dream_city/time_and_sky/__init__.py` |
| `src/smart_grid/core/astronomy.py` | `dream_city/time_and_sky/sun_and_moon.py` |
| `src/smart_grid/core/city.py` | `dream_city/town_map/city_layout.py` |
| `src/smart_grid/core/clock.py` | `dream_city/time_and_sky/simulation_clock.py` |
| `src/smart_grid/core/clouds.py` | `dream_city/time_and_sky/moving_clouds.py` |
| `src/smart_grid/core/conditions.py` | `dream_city/weather/live_weather.py` |
| `src/smart_grid/core/grid_interface.py` | `bridge/city_ai_messages.py` |
| `src/smart_grid/core/network.py` | `dream_city/town_map/power_lines.py` |
| `src/smart_grid/core/site.py` | `dream_city/time_and_sky/town_location.py` |
| `src/smart_grid/core/sky.py` | `dream_city/time_and_sky/sunlight.py` |
| `src/smart_grid/grid_assets/__init__.py` | `dream_city/power_equipment/__init__.py` |
| `src/smart_grid/grid_assets/battery.py` | `dream_city/power_equipment/battery.py` |
| `src/smart_grid/grid_assets/breakers.py` | `dream_city/power_equipment/breakers.py` |
| `src/smart_grid/grid_assets/datasheets.py` | `dream_city/power_equipment/datasheet_reader.py` |
| `src/smart_grid/grid_assets/flywheels.py` | `dream_city/power_equipment/flywheels.py` |
| `src/smart_grid/grid_assets/grid.py` | `dream_city/power_equipment/grid_physics.py` |
| `src/smart_grid/grid_assets/grid_frequency.py` | `dream_city/power_equipment/grid_frequency.py` |
| `src/smart_grid/grid_assets/nuclear_plant.py` | `dream_city/power_equipment/nuclear_plant.py` |
| `src/smart_grid/grid_assets/world.py` | `dream_city/power_equipment/world_simulation.py` |
| `src/smart_grid/grid_brain/__init__.py` | `smart_grid_ai/__init__.py` |
| `src/smart_grid/grid_brain/brain_data.py` | `smart_grid_ai/ai_data_loader.py` |
| `src/smart_grid/grid_brain/control_algorithm.py` | `smart_grid_ai/control_algorithm/control_algorithm.py` |
| `src/smart_grid/grid_brain/nuclear_forecast.py` | `smart_grid_ai/nuclear_forecaster/nuclear_forecaster.py` |
| `src/smart_grid/solar/__init__.py` | `dream_city/solar_panels/__init__.py` |
| `src/smart_grid/solar/rooftop_solar.py` | `dream_city/solar_panels/rooftop_solar.py` |
| `src/smart_grid/virtual_city_engine/__init__.py` | `dream_city/__init__.py` |
| `src/smart_grid/virtual_city_engine/data_center.py` | `dream_city/electricity_use/data_center_power.py` |
| `src/smart_grid/virtual_city_engine/demand_model.py` | `dream_city/electricity_use/electricity_demand_mlp.py` |
| `src/smart_grid/virtual_city_engine/engine.py` | `dream_city/city_engine.py` |
| `src/smart_grid/virtual_city_engine/house_tiles.py` | `dream_city/electricity_use/house_tiles.py` |
| `src/smart_grid/virtual_city_engine/modes.py` | `dream_city/run_modes.py` |
| `src/smart_grid/virtual_city_engine/weather_generator.py` | `dream_city/weather/weather_generator.py` |
| `src/smart_grid/virtual_city_engine/weather_lstm.py` | `dream_city/weather/weather_lstm.py` |
| `src/smart_grid/virtual_city_engine/weather_service.py` | `dream_city/weather/weather_forecast_service.py` |
| `src/smart_grid/virtual_city_engine/weather_statistics.py` | `dream_city/weather/weather_quality_checks.py` |
| `ui/__init__.py` | `dream_city/city_drawing/__init__.py` |
| `ui/building_art.py` | `dream_city/city_drawing/building_art.py` |
| `ui/camera.py` | `dream_city/city_drawing/camera.py` |
| `ui/city_view.py` | `dream_city/city_drawing/city_view.py` |
| `ui/control_panel.py` | `bridge/screens/control_panel.py` |
| `ui/controls_window.py` | `bridge/screens/controls_window.py` |
| `ui/graphs.py` | `bridge/screens/graphs.py` |
| `ui/grid_panels.py` | `bridge/screens/grid_panels.py` |
| `ui/iso.py` | `dream_city/city_drawing/isometric_math.py` |
| `ui/lighting.py` | `dream_city/city_drawing/day_night_lighting.py` |
| `ui/painter.py` | `dream_city/city_drawing/painter.py` |
| `ui/sky_panel.py` | `dream_city/city_drawing/sky_panel.py` |
| `ui/styles.py` | `dream_city/city_drawing/colours.py` |
| `ui/weather_fx.py` | `dream_city/city_drawing/weather_effects.py` |

## Settings

Only one value changed: `data.folder` in `brain.yaml` (`data_for_brain` -> `smart_grid_ai/data_for_the_ai`).

| Old place | New place |
| --- | --- |
| `config/brain.yaml` | `smart_grid_ai/settings/brain.yaml` |
| `config/city.yaml` | `dream_city/settings/city.yaml` |
| `config/dataset.yaml` | `dream_city/settings/dataset.yaml` |
| `config/grid.yaml` | `bridge/settings/grid.yaml` |
| `config/solar.yaml` | `dream_city/settings/solar.yaml` |

## Tests

Each test file is named after the file it tests.

| Old place | New place |
| --- | --- |
| `tests/control_room/test_grid_report.py` | `bridge/tests/test_grid_report.py` |
| `tests/control_room/test_live_grid.py` | `bridge/tests/test_live_grid.py` |
| `tests/control_room/test_what_if.py` | `bridge/tests/test_what_if.py` |
| `tests/core/test_astronomy.py` | `dream_city/tests/test_sun_and_moon.py` |
| `tests/core/test_city.py` | `dream_city/tests/test_city_layout.py` |
| `tests/core/test_clock.py` | `dream_city/tests/test_simulation_clock.py` |
| `tests/core/test_conditions.py` | `dream_city/tests/test_live_weather.py` |
| `tests/core/test_grid_interface.py` | `bridge/tests/test_city_ai_messages.py` |
| `tests/core/test_network.py` | `dream_city/tests/test_power_lines.py` |
| `tests/core/test_sky.py` | `dream_city/tests/test_sunlight.py` |
| `tests/grid_assets/test_battery.py` | `dream_city/tests/test_battery.py` |
| `tests/grid_assets/test_breakers.py` | `dream_city/tests/test_breakers.py` |
| `tests/grid_assets/test_flywheels.py` | `dream_city/tests/test_flywheels.py` |
| `tests/grid_assets/test_grid.py` | `dream_city/tests/test_grid_physics.py` |
| `tests/grid_assets/test_grid_frequency.py` | `dream_city/tests/test_grid_frequency.py` |
| `tests/grid_assets/test_nuclear_plant.py` | `dream_city/tests/test_nuclear_plant.py` |
| `tests/grid_brain/conftest.py` | `smart_grid_ai/tests/conftest.py` |
| `tests/grid_brain/test_boundary.py` | `smart_grid_ai/tests/test_black_box_rule.py` |
| `tests/grid_brain/test_brain_data.py` | `smart_grid_ai/tests/test_ai_data_loader.py` |
| `tests/grid_brain/test_control_algorithm.py` | `smart_grid_ai/tests/test_control_algorithm.py` |
| `tests/grid_brain/test_nuclear_forecast.py` | `smart_grid_ai/tests/test_nuclear_forecaster.py` |
| `tests/grid_brain/test_train_forecaster.py` | `smart_grid_ai/tests/test_train_nuclear_forecaster.py` |
| `tests/scripts/test_build_dataset.py` | `dream_city/tests/test_build_dataset.py` |
| `tests/scripts/test_export_meter_log.py` | `bridge/tests/test_export_meter_log.py` |
| `tests/scripts/test_run_brain_scenarios.py` | `bridge/tests/test_run_stress_tests.py` |
| `tests/scripts/test_season_for.py` | `dream_city/tests/test_season_for.py` |
| `tests/solar/test_rooftop_solar.py` | `dream_city/tests/test_rooftop_solar.py` |
| `tests/solar/test_rooftop_solar_fleet.py` | `dream_city/tests/test_rooftop_solar_fleet.py` |
| `tests/ui/test_app_smoke.py` | `bridge/tests/test_app_smoke.py` |
| `tests/ui/test_city_view.py` | `dream_city/tests/test_city_view.py` |
| `tests/ui/test_controls_window.py` | `bridge/tests/test_controls_window.py` |
| `tests/ui/test_graphs.py` | `bridge/tests/test_graphs.py` |
| `tests/ui/test_grid_panels.py` | `bridge/tests/test_grid_panels.py` |
| `tests/ui/test_iso.py` | `dream_city/tests/test_isometric_math.py` |
| `tests/ui/test_lighting.py` | `dream_city/tests/test_day_night_lighting.py` |
| `tests/virtual_city_engine/conftest.py` | `dream_city/tests/conftest.py` |
| `tests/virtual_city_engine/test_data_center.py` | `dream_city/tests/test_data_center_power.py` |
| `tests/virtual_city_engine/test_demand_model.py` | `dream_city/tests/test_electricity_demand_mlp.py` |
| `tests/virtual_city_engine/test_engine.py` | `dream_city/tests/test_city_engine.py` |
| `tests/virtual_city_engine/test_engine_generate.py` | `dream_city/tests/test_city_engine_generate.py` |
| `tests/virtual_city_engine/test_house_tiles.py` | `dream_city/tests/test_house_tiles.py` |
| `tests/virtual_city_engine/test_modes.py` | `dream_city/tests/test_run_modes.py` |
| `tests/virtual_city_engine/test_weather_generator.py` | `dream_city/tests/test_weather_generator.py` |
| `tests/virtual_city_engine/test_weather_lstm.py` | `dream_city/tests/test_weather_lstm.py` |
| `tests/virtual_city_engine/test_weather_service.py` | `dream_city/tests/test_weather_forecast_service.py` |
| `tests/virtual_city_engine/test_weather_statistics.py` | `dream_city/tests/test_weather_quality_checks.py` |

## Docs, figures, stress-test results

| Old place | New place |
| --- | --- |
| `CLAUDE.md` | `docs/PROJECT_BRIEF.md` (renamed later the same day) |
| `data_for_city/README.md` | `dream_city/data_to_train_the_city/README.md` |
| `data_for_city/figures/dream_city_week_january.png` | `dream_city/data_to_train_the_city/figures/dream_city_week_january.png` |
| `data_for_city/figures/dream_city_week_july.png` | `dream_city/data_to_train_the_city/figures/dream_city_week_july.png` |
| `data_for_city/figures/validation_daily_means.png` | `dream_city/data_to_train_the_city/figures/validation_daily_means.png` |
| `data_for_city/figures/validation_daily_shape.png` | `dream_city/data_to_train_the_city/figures/validation_daily_shape.png` |
| `docs/brain_logs/a.json` | `bridge/stress_test_results/logs/a.json` |
| `docs/brain_logs/a.txt` | `bridge/stress_test_results/logs/a.txt` |
| `docs/brain_logs/b.json` | `bridge/stress_test_results/logs/b.json` |
| `docs/brain_logs/b.txt` | `bridge/stress_test_results/logs/b.txt` |
| `docs/brain_logs/baseline_stage5.json` | `bridge/stress_test_results/logs/baseline_stage5.json` |
| `docs/brain_logs/c.json` | `bridge/stress_test_results/logs/c.json` |
| `docs/brain_logs/c.txt` | `bridge/stress_test_results/logs/c.txt` |
| `docs/brain_logs/d.json` | `bridge/stress_test_results/logs/d.json` |
| `docs/brain_logs/d.txt` | `bridge/stress_test_results/logs/d.txt` |
| `docs/brain_logs/e.json` | `bridge/stress_test_results/logs/e.json` |
| `docs/brain_logs/e.txt` | `bridge/stress_test_results/logs/e.txt` |
| `docs/brain_logs/f.json` | `bridge/stress_test_results/logs/f.json` |
| `docs/brain_logs/f.txt` | `bridge/stress_test_results/logs/f.txt` |
| `docs/brain_logs/g.json` | `bridge/stress_test_results/logs/g.json` |
| `docs/brain_logs/g.txt` | `bridge/stress_test_results/logs/g.txt` |
| `docs/brain_logs/h.json` | `bridge/stress_test_results/logs/h.json` |
| `docs/brain_logs/h.txt` | `bridge/stress_test_results/logs/h.txt` |
| `docs/brain_logs/h2.json` | `bridge/stress_test_results/logs/h2.json` |
| `docs/brain_logs/h2.txt` | `bridge/stress_test_results/logs/h2.txt` |
| `docs/brain_report.md` | `bridge/stress_test_results/stress_test_report.md` |
| `docs/figures/brain/a.png` | `bridge/stress_test_results/figures/a.png` |
| `docs/figures/brain/b.png` | `bridge/stress_test_results/figures/b.png` |
| `docs/figures/brain/c.png` | `bridge/stress_test_results/figures/c.png` |
| `docs/figures/brain/d.png` | `bridge/stress_test_results/figures/d.png` |
| `docs/figures/brain/e.png` | `bridge/stress_test_results/figures/e.png` |
| `docs/figures/brain/f.png` | `bridge/stress_test_results/figures/f.png` |
| `docs/figures/brain/g.png` | `bridge/stress_test_results/figures/g.png` |
| `docs/figures/brain/h.png` | `bridge/stress_test_results/figures/h.png` |
| `docs/figures/brain/h2.png` | `bridge/stress_test_results/figures/h2.png` |
| `docs/figures/data_center_inspector.png` | `docs/screenshots/data_center_inspector.png` |
| `docs/figures/forecast/january_trap.png` | `smart_grid_ai/nuclear_forecaster/report/figures/january_trap.png` |
| `docs/figures/forecast/summer_week.png` | `smart_grid_ai/nuclear_forecaster/report/figures/summer_week.png` |
| `docs/figures/forecast/winter_week.png` | `smart_grid_ai/nuclear_forecaster/report/figures/winter_week.png` |
| `docs/figures/step2_tiles_summer_winter.png` | `dream_city/electricity_use/figures/step2_tiles_summer_winter.png` |
| `docs/figures/step3_demand_scores.json` | `dream_city/electricity_use/figures/step3_demand_scores.json` |
| `docs/figures/step3_slider_test.png` | `dream_city/electricity_use/figures/step3_slider_test.png` |
| `docs/figures/step3_test_weeks.png` | `dream_city/electricity_use/figures/step3_test_weeks.png` |
| `docs/figures/step4_app_city.png` | `docs/screenshots/step4_app_city.png` |
| `docs/figures/step5_annual.png` | `dream_city/weather/figures/step5_annual.png` |
| `docs/figures/step5_app_lstm.png` | `dream_city/weather/figures/step5_app_lstm.png` |
| `docs/figures/step5_daily_cycle.png` | `dream_city/weather/figures/step5_daily_cycle.png` |
| `docs/figures/step5_monthly.png` | `dream_city/weather/figures/step5_monthly.png` |
| `docs/figures/step5_sample_weeks.png` | `dream_city/weather/figures/step5_sample_weeks.png` |
| `docs/figures/step5_training.png` | `dream_city/weather/figures/step5_training.png` |
| `docs/figures/step5_weather_scores.json` | `dream_city/weather/figures/step5_weather_scores.json` |
| `docs/forecast_report.md` | `smart_grid_ai/nuclear_forecaster/report/forecast_report.md` |
| `docs/reference_city.png` | `dream_city/city_drawing/reference_city.png` |

## Data (git-ignored: moved on disk, never committed)

| Old place | New place |
| --- | --- |
| `data_for_city/raw/benchmarks/acis_DFW_2022_2024.json` | `dream_city/data_to_train_the_city/raw_downloads/benchmarks/acis_DFW_2022_2024.json` |
| `data_for_city/raw/benchmarks/acis_IAH_2022_2024.json` | `dream_city/data_to_train_the_city/raw_downloads/benchmarks/acis_IAH_2022_2024.json` |
| `data_for_city/raw/benchmarks/Native_Load_2022.zip` | `dream_city/data_to_train_the_city/raw_downloads/benchmarks/Native_Load_2022.zip` |
| `data_for_city/raw/benchmarks/Native_Load_2023.zip` | `dream_city/data_to_train_the_city/raw_downloads/benchmarks/Native_Load_2023.zip` |
| `data_for_city/raw/benchmarks/Native_Load_2024.zip` | `dream_city/data_to_train_the_city/raw_downloads/benchmarks/Native_Load_2024.zip` |
| `data_for_city/raw/benchmarks/pvgis_nsrdb_houston.json` | `dream_city/data_to_train_the_city/raw_downloads/benchmarks/pvgis_nsrdb_houston.json` |
| `data_for_city/raw/ercot/ERCOT_Backcasted_Load_Profiles_2021.zip` | `dream_city/data_to_train_the_city/raw_downloads/ercot/ERCOT_Backcasted_Load_Profiles_2021.zip` |
| `data_for_city/raw/ercot/ERCOT_Backcasted_Load_Profiles_2022.zip` | `dream_city/data_to_train_the_city/raw_downloads/ercot/ERCOT_Backcasted_Load_Profiles_2022.zip` |
| `data_for_city/raw/ercot/ERCOT_Backcasted_Load_Profiles_2023.zip` | `dream_city/data_to_train_the_city/raw_downloads/ercot/ERCOT_Backcasted_Load_Profiles_2023.zip` |
| `data_for_city/raw/ercot/ERCOT_Backcasted_Load_Profiles_2024.zip` | `dream_city/data_to_train_the_city/raw_downloads/ercot/ERCOT_Backcasted_Load_Profiles_2024.zip` |
| `data_for_city/raw/ercot/ercot_COAST_2021_extract.csv` | `dream_city/data_to_train_the_city/raw_downloads/ercot/ercot_COAST_2021_extract.csv` |
| `data_for_city/raw/ercot/ercot_COAST_2022_extract.csv` | `dream_city/data_to_train_the_city/raw_downloads/ercot/ercot_COAST_2022_extract.csv` |
| `data_for_city/raw/ercot/ercot_COAST_2023_extract.csv` | `dream_city/data_to_train_the_city/raw_downloads/ercot/ercot_COAST_2023_extract.csv` |
| `data_for_city/raw/ercot/ercot_COAST_2024_extract.csv` | `dream_city/data_to_train_the_city/raw_downloads/ercot/ercot_COAST_2024_extract.csv` |
| `data_for_city/raw/ercot/Profile_Type_Counts.zip` | `dream_city/data_to_train_the_city/raw_downloads/ercot/Profile_Type_Counts.zip` |
| `data_for_city/raw/nasa_power/nasa_power_hourly_20220101_20221231.json` | `dream_city/data_to_train_the_city/raw_downloads/nasa_power/nasa_power_hourly_20220101_20221231.json` |
| `data_for_city/raw/nasa_power/nasa_power_hourly_20230101_20231231.json` | `dream_city/data_to_train_the_city/raw_downloads/nasa_power/nasa_power_hourly_20230101_20231231.json` |
| `data_for_city/raw/nasa_power/nasa_power_hourly_20240101_20241231.json` | `dream_city/data_to_train_the_city/raw_downloads/nasa_power/nasa_power_hourly_20240101_20241231.json` |
| `data_for_city/raw/nasa_power/nasa_power_hourly_20250101_20250101.json` | `dream_city/data_to_train_the_city/raw_downloads/nasa_power/nasa_power_hourly_20250101_20250101.json` |
| `data_for_city/processed/dream_city_facilities_hourly_2022_2024.csv` | `dream_city/data_to_train_the_city/clean_dataset/dream_city_facilities_hourly_2022_2024.csv` |
| `data_for_city/processed/dream_city_hourly_2022_2024.csv` | `dream_city/data_to_train_the_city/clean_dataset/dream_city_hourly_2022_2024.csv` |
| `data_for_brain/area_meters_hourly.csv` | `smart_grid_ai/data_for_the_ai/area_meters_hourly.csv` |
| `data_for_brain/meter_log_hourly.csv` | `smart_grid_ai/data_for_the_ai/meter_log_hourly.csv` |
| `data_for_brain/weather_forecast.csv` | `smart_grid_ai/data_for_the_ai/weather_forecast.csv` |

## Trained models (git-ignored)

The two `.joblib` files were re-labelled, not retrained: their stored class addresses were changed from the old module names to the new ones; every weight is the same. The originals are kept outside the repo in `Desktop/reorg_check/originals/`.

| Old place | New place |
| --- | --- |
| `models/demand_model.joblib` | `dream_city/electricity_use/trained_model/demand_model.joblib  (re-labelled)` |
| `models/demand_model.json` | `dream_city/electricity_use/trained_model/demand_model.json` |
| `models/weather_lstm.pt` | `dream_city/weather/trained_model/weather_lstm.pt` |
| `models/weather_lstm.json` | `dream_city/weather/trained_model/weather_lstm.json` |
| `models/nuclear_forecast.joblib` | `smart_grid_ai/nuclear_forecaster/trained_model/nuclear_forecast.joblib  (re-labelled)` |
| `models/nuclear_forecast.json` | `smart_grid_ai/nuclear_forecaster/trained_model/nuclear_forecast.json` |
