import math


class RooftopSolarModel:
    """Estimate rooftop PV active power in kW."""

    def __init__(self, home_count=80):
        if not isinstance(home_count, int) or home_count < 0:
            raise ValueError(
                "home_count must be a nonnegative integer."
            )

        self.home_count = home_count

        self.dc_kw_per_home = 6.0
        self.ac_kw_per_home = 5.0
        self.inverter_efficiency = 0.96

        self.peak_irradiance_w_m2 = 1000.0

    def calculate(self, hour, cloud_cover_percent=0.0):
        if not math.isfinite(hour):
            raise ValueError("hour must be finite.")

        if (
            not math.isfinite(cloud_cover_percent)
            or not 0 <= cloud_cover_percent <= 100
        ):
            raise ValueError(
                "Cloud cover must be between 0 and 100."
            )

        hour = hour % 24

        # Simplified clear-day sunlight profile.
        if 6 < hour < 18:
            daylight_factor = math.sin(
                math.pi * (hour - 6) / 12
            )
        else:
            daylight_factor = 0.0

        # Educational weather assumption:
        # 100% cloud cover leaves 20% of clear-sky irradiance.
        cloud_transmission = (
            1.0 - 0.8 * cloud_cover_percent / 100.0
        )

        irradiance = (
            self.peak_irradiance_w_m2
            * daylight_factor
            * cloud_transmission
        )

        total_dc_capacity_kw = (
            self.home_count * self.dc_kw_per_home
        )

        total_ac_capacity_kw = (
            self.home_count * self.ac_kw_per_home
        )

        dc_power_kw = (
            total_dc_capacity_kw
            * irradiance
            / 1000.0
        )

        # Inverter conversion losses and AC clipping.
        ac_power_kw = min(
            dc_power_kw * self.inverter_efficiency,
            total_ac_capacity_kw,
        )

        per_home_ac_kw = (
            ac_power_kw / self.home_count
            if self.home_count > 0
            else 0.0
        )

        return {
            "hour": hour,
            "cloud_cover_percent": cloud_cover_percent,
            "irradiance_w_m2": irradiance,
            "dc_power_kw": dc_power_kw,
            "ac_power_kw": ac_power_kw,
            "per_home_ac_kw": per_home_ac_kw,
        }


def main():
    model = RooftopSolarModel(home_count=80)

    print("CLEAR-DAY ROOFTOP SOLAR")
    print("Hour | Irradiance W/m2 | Total AC kW")

    for hour in (0, 6, 9, 12, 15, 18, 21):
        result = model.calculate(hour)

        print(
            f"{hour:>4} | "
            f"{result['irradiance_w_m2']:>15.1f} | "
            f"{result['ac_power_kw']:>11.2f}"
        )

    cloudy_noon = model.calculate(
        hour=12,
        cloud_cover_percent=50,
    )

    print("\nNOON WITH 50% CLOUD COVER")
    print(
        f"Total AC power: "
        f"{cloudy_noon['ac_power_kw']:.2f} kW"
    )


if __name__ == "__main__":
    main()