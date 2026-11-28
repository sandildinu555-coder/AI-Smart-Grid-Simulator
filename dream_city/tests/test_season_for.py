"""Sandil's drill: write season_for() in dream_city/data_to_train_the_city/build_dataset.py until these pass.

    pytest dream_city/tests/test_season_for.py
"""

import pytest

from dream_city.data_to_train_the_city.build_dataset import season_for


@pytest.mark.parametrize("month, season", [
    (12, "winter"), (1, "winter"), (2, "winter"),
    (3, "spring"), (4, "spring"), (5, "spring"),
    (6, "summer"), (7, "summer"), (8, "summer"),
    (9, "fall"), (10, "fall"), (11, "fall"),
])
def test_every_month_gets_its_meteorological_season(month, season):
    assert season_for(month) == season


@pytest.mark.parametrize("not_a_month", [0, 13, -1])
def test_a_number_that_is_not_a_month_is_rejected(not_a_month):
    with pytest.raises(ValueError):
        season_for(not_a_month)
