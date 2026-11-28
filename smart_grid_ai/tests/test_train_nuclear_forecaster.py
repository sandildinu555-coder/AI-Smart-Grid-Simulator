"""smart_grid_ai/nuclear_forecaster/train_nuclear_forecaster.py: the contest is honest and runs end to end."""

from smart_grid_ai.nuclear_forecaster.train_nuclear_forecaster import pick_winner, quick_settings, run_contest
from smart_grid_ai.ai_data_loader import load_brain_config


def test_the_winner_is_chosen_on_validation_and_the_backtest_never_on_2024():
    results = {"good_on_2024": {"selection_mae": 2.0, "validation": {"mae": 2.0}, "test": {"mae": 1.0}},
               "good_before_2024": {"selection_mae": 1.5, "validation": {"mae": 1.8}, "test": {"mae": 3.0}}}
    assert pick_winner(results) == "good_before_2024"


def test_the_whole_contest_runs_on_made_up_data(fake_brain_data):
    log, forecast = fake_brain_data(days=60, step_day=45)
    config = quick_settings(load_brain_config())
    nf = config["nuclear_forecast"]
    nf["split"] = {"train": ["2023-11-13", "2023-12-10"], "validation": ["2023-12-11", "2023-12-17"],
                   "test": ["2023-12-18", "2024-01-04"]}
    nf["january_check"] = ["2023-12-21", "2023-12-27"]          # the week right after the made-up step
    nf["backtest"] = {"train": ["2023-11-13", "2023-11-26"], "validation": ["2023-11-27", "2023-12-03"],
                      "score": ["2023-12-04", "2023-12-10"], "january_check": ["2023-12-04", "2023-12-10"]}
    models, parts, results = run_contest(config, log, forecast, say=lambda message: None)
    assert list(results) == ["seasonal_naive", "boosting_level", "boosting_change", "mlp_level", "mlp_change",
                             "lstm_level", "lstm_change"]
    assert len(parts["test"]) == 18
    for r in results.values():
        assert r["validation"]["mae"] > 0 and r["backtest"]["mae"] > 0 and r["test"]["january_mae"] is not None
        assert r["selection_mae"] == (r["validation"]["mae"] + r["backtest"]["mae"]) / 2
        assert abs(r["test"]["under_mae"] + r["test"]["over_mae"] - r["test"]["mae"]) < 1e-6
