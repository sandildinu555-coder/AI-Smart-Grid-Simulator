import unittest

import pandas as pd

from dream_city.solar_panels.rooftop_solar import RoofSolarModel, TIMEZONE


def local_time(hour):
    return pd.Timestamp(
        f"2026-06-21 {hour:02d}:00",
        tz=TIMEZONE,
    )


class RoofSolarModelTests(unittest.TestCase):
    def test_east_roof_produces_more_in_morning(self):
        east = RoofSolarModel(30, 90)
        west = RoofSolarModel(30, 270)

        east_power = east.calculate(
            local_time(9)
        )["ac_power_kw"]

        west_power = west.calculate(
            local_time(9)
        )["ac_power_kw"]

        self.assertGreater(east_power, west_power)

    def test_west_roof_produces_more_in_evening(self):
        east = RoofSolarModel(30, 90)
        west = RoofSolarModel(30, 270)

        east_power = east.calculate(
            local_time(17)
        )["ac_power_kw"]

        west_power = west.calculate(
            local_time(17)
        )["ac_power_kw"]

        self.assertGreater(west_power, east_power)

    def test_nighttime_output_is_zero(self):
        roof = RoofSolarModel()
        result = roof.calculate(local_time(23))

        self.assertEqual(result["ac_power_kw"], 0.0)

    def test_inverter_limit_is_respected(self):
        roof = RoofSolarModel()

        for hour in range(24):
            with self.subTest(hour=hour):
                result = roof.calculate(local_time(hour))

                self.assertGreaterEqual(
                    result["ac_power_kw"], 0.0
                )
                # 14 panels x 349 VA Enphase IQ8A = 4.886 kW.
                self.assertLessEqual(
                    result["ac_power_kw"], roof.ac_limit_kw
                )

    def test_clouds_reduce_available_power(self):
        roof = RoofSolarModel()

        clear = roof.calculate(
            local_time(9),
            cloud_cover_percent=0,
        )
        cloudy = roof.calculate(
            local_time(9),
            cloud_cover_percent=50,
        )

        self.assertLess(
            cloudy["ac_power_kw"],
            clear["ac_power_kw"],
        )

    def test_hotter_air_reduces_power(self):
        roof = RoofSolarModel()

        cool = roof.calculate(
            local_time(9),
            air_temperature_c=15,
        )
        hot = roof.calculate(
            local_time(9),
            air_temperature_c=40,
        )

        self.assertLess(
            hot["ac_power_kw"],
            cool["ac_power_kw"],
        )

    def test_timezone_is_required(self):
        roof = RoofSolarModel()

        with self.assertRaises(ValueError):
            roof.calculate("2026-06-21 12:00")


if __name__ == "__main__":
    unittest.main()