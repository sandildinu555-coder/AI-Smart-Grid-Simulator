import math

import pandas as pd
import pvlib
from pvlib.location import Location


TIMEZONE = "America/New_York"


class RoofSolarModel:
    def __init__(
        self,
        roof_tilt_deg=30.0,
        roof_azimuth_deg=180.0,
    ):
        if (
            not math.isfinite(roof_tilt_deg)
            or not 0 <= roof_tilt_deg <= 90
        ):
            raise ValueError("Roof tilt must be between 0 and 90.")

        if (
            not math.isfinite(roof_azimuth_deg)
            or not 0 <= roof_azimuth_deg < 360
        ):
            raise ValueError(
                "Roof azimuth must be between 0 and less than 360."
            )

        self.roof_tilt_deg = roof_tilt_deg
        self.roof_azimuth_deg = roof_azimuth_deg

        # Electrical assumptions for one house.
        self.dc_capacity_kw = 6.0
        self.ac_limit_kw = 5.0
        self.inverter_efficiency = 0.96

        # Relative DC power change per degree Celsius.
        self.temperature_coefficient = -0.004

        # Reference location for solar calculations.
        self.site = Location(
            latitude=35.7796,
            longitude=-78.6382,
            tz=TIMEZONE,
            altitude=96,
            name="Solar reference location",
        )

        # Example close-mounted module temperature parameters.
        self.temperature_parameters = (
            pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS[
                "sapm"
            ]["close_mount_glass_glass"]
        )

    def calculate(
        self,
        timestamp,
        cloud_cover_percent=0.0,
        air_temperature_c=25.0,
        wind_speed_m_s=1.0,
    ):
        timestamp = pd.Timestamp(timestamp)

        if timestamp.tzinfo is None:
            raise ValueError(
                "Timestamp must include a timezone."
            )

        if (
            not math.isfinite(cloud_cover_percent)
            or not 0 <= cloud_cover_percent <= 100
        ):
            raise ValueError(
                "Cloud cover must be between 0 and 100."
            )

        if not math.isfinite(air_temperature_c):
            raise ValueError("Air temperature must be finite.")

        if (
            not math.isfinite(wind_speed_m_s)
            or wind_speed_m_s < 0
        ):
            raise ValueError(
                "Wind speed must be finite and nonnegative."
            )

        times = pd.DatetimeIndex(
            [timestamp]
        ).tz_convert(TIMEZONE)

        position = self.site.get_solarposition(times)

        elevation = float(
            position["apparent_elevation"].iloc[0]
        )
        solar_azimuth = float(
            position["azimuth"].iloc[0]
        )

        poa_irradiance = 0.0

        if elevation > 0:
            clear_sky = self.site.get_clearsky(
                times,
                solar_position=position,
            )

            # Simplified cloud attenuation.
            # This is not a detailed atmospheric cloud model.
            transmission = (
                1.0 - 0.8 * cloud_cover_percent / 100.0
            )

            dni = (
                float(clear_sky["dni"].iloc[0])
                * transmission
            )
            ghi = (
                float(clear_sky["ghi"].iloc[0])
                * transmission
            )
            dhi = (
                float(clear_sky["dhi"].iloc[0])
                * transmission
            )

            plane_irradiance = (
                pvlib.irradiance.get_total_irradiance(
                    surface_tilt=self.roof_tilt_deg,
                    surface_azimuth=self.roof_azimuth_deg,
                    solar_zenith=float(
                        position["apparent_zenith"].iloc[0]
                    ),
                    solar_azimuth=solar_azimuth,
                    dni=dni,
                    ghi=ghi,
                    dhi=dhi,
                    albedo=0.2,
                    model="isotropic",
                )
            )

            poa_irradiance = max(
                0.0,
                float(plane_irradiance["poa_global"]),
            )

        cell_temperature = float(
            pvlib.temperature.sapm_cell(
                poa_global=poa_irradiance,
                temp_air=air_temperature_c,
                wind_speed=wind_speed_m_s,
                **self.temperature_parameters,
            )
        )

        # Simplified PVWatts-style DC power relationship.
        temperature_factor = (
            1.0
            + self.temperature_coefficient
            * (cell_temperature - 25.0)
        )

        dc_power_kw = max(
            0.0,
            self.dc_capacity_kw
            * (poa_irradiance / 1000.0)
            * temperature_factor,
        )

        ac_power_kw = min(
            self.ac_limit_kw,
            dc_power_kw * self.inverter_efficiency,
        )

        return {
            "solar_elevation_deg": elevation,
            "solar_azimuth_deg": solar_azimuth,
            "poa_irradiance_w_m2": poa_irradiance,
            "cell_temperature_c": cell_temperature,
            "dc_power_kw": dc_power_kw,
            "ac_power_kw": ac_power_kw,
        }


def main():
    roofs = {
        "East": RoofSolarModel(30, 90),
        "South": RoofSolarModel(30, 180),
        "West": RoofSolarModel(30, 270),
    }

    print("AVAILABLE AC POWER PER HOUSE")
    print("Time  | East kW | South kW | West kW")

    for hour in (6, 9, 12, 15, 18, 21):
        timestamp = pd.Timestamp(
            f"2026-06-21 {hour:02d}:00",
            tz=TIMEZONE,
        )

        powers = {
            name: roof.calculate(timestamp)["ac_power_kw"]
            for name, roof in roofs.items()
        }

        print(
            f"{hour:02d}:00 | "
            f"{powers['East']:7.2f} | "
            f"{powers['South']:8.2f} | "
            f"{powers['West']:7.2f}"
        )


if __name__ == "__main__":
    main()