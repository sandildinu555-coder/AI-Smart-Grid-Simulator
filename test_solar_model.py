import unittest

from solar_model import RooftopSolarModel


class SolarModelTests(unittest.TestCase):
    def setUp(self):
        self.model = RooftopSolarModel(home_count=80)

    def test_nighttime_output_is_zero(self):
        for hour in (0, 6, 18, 23):
            with self.subTest(hour=hour):
                result = self.model.calculate(hour)

                self.assertEqual(
                    result["ac_power_kw"],
                    0.0,
                )

    def test_clear_noon_is_inverter_limited(self):
        result = self.model.calculate(hour=12)

        self.assertAlmostEqual(
            result["dc_power_kw"],
            480.0,
        )

        self.assertAlmostEqual(
            result["ac_power_kw"],
            400.0,
        )

    def test_half_clouds_known_output(self):
        result = self.model.calculate(
            hour=12,
            cloud_cover_percent=50,
        )

        self.assertAlmostEqual(
            result["irradiance_w_m2"],
            600.0,
        )

        self.assertAlmostEqual(
            result["ac_power_kw"],
            276.48,
        )

    def test_house_outputs_sum_to_total(self):
        result = self.model.calculate(
            hour=9,
            cloud_cover_percent=30,
        )

        self.assertAlmostEqual(
            result["per_home_ac_kw"] * 80,
            result["ac_power_kw"],
        )

    def test_zero_houses_produce_zero_power(self):
        empty_model = RooftopSolarModel(home_count=0)
        result = empty_model.calculate(hour=12)

        self.assertEqual(result["ac_power_kw"], 0.0)
        self.assertEqual(result["per_home_ac_kw"], 0.0)

    def test_invalid_cloud_cover_is_rejected(self):
        for cloud_cover in (-1, 101):
            with self.subTest(cloud_cover=cloud_cover):
                with self.assertRaises(ValueError):
                    self.model.calculate(
                        hour=12,
                        cloud_cover_percent=cloud_cover,
                    )


if __name__ == "__main__":
    unittest.main()