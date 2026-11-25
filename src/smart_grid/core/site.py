"""Where the town is, and where REPLAY starts. Read from config/city.yaml.

Engine side: never imports Pygame.
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"
CITY_CONFIG = CONFIG_DIR / "city.yaml"


@dataclass(frozen=True)
class Site:
    name: str
    latitude: float        # degrees north
    longitude: float       # degrees east (west is negative)
    elevation_m: float
    timezone: str          # IANA name, e.g. "America/Chicago"

    def __post_init__(self):
        if not -90 <= self.latitude <= 90:
            raise ValueError(f"latitude {self.latitude} is not between -90 and 90")
        if not -180 <= self.longitude <= 180:
            raise ValueError(f"longitude {self.longitude} is not between -180 and 180")
        ZoneInfo(self.timezone)   # raises if the time zone name is unknown

    @property
    def zone(self):
        return ZoneInfo(self.timezone)


def _read(path):
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_site(path=CITY_CONFIG):
    spec = _read(path)["site"]
    return Site(
        name=spec["name"],
        latitude=float(spec["latitude"]),
        longitude=float(spec["longitude"]),
        elevation_m=float(spec["elevation_m"]),
        timezone=spec["timezone"],
    )


def load_replay_start(path=CITY_CONFIG):
    """Where REPLAY starts (simulation.replay_start) as a timezone-aware Houston datetime."""
    data = _read(path)
    zone = ZoneInfo(data["site"]["timezone"])
    start = datetime.fromisoformat(str(data["simulation"]["replay_start"]))
    return start.replace(tzinfo=zone) if start.tzinfo is None else start.astimezone(zone)
