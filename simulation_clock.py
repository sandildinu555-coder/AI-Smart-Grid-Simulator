"""Simulation time: a real calendar date and time in the town's time zone.

The clock keeps UTC internally (physics such as the Sun's position needs it)
and shows local time on screen (with daylight saving: EDT in summer, EST in
winter). At the default speed, 1 real minute = 1 simulated hour.
"""

import calendar
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo


class SimulationClock:
    # Simulated seconds per real second. 60x: 1 real minute = 1 sim hour.
    SPEEDS = (1, 10, 60, 600, 3600)
    DEFAULT_SPEED = 60

    def __init__(self, start="2026-06-21 05:30", timezone_name="America/New_York"):
        self.zone = ZoneInfo(timezone_name)

        if isinstance(start, str):
            start = datetime.fromisoformat(start)
        if start.tzinfo is None:
            start = start.replace(tzinfo=self.zone)

        self.start_utc = start.astimezone(timezone.utc)
        self.elapsed_seconds = 0.0

        self.speed_index = self.SPEEDS.index(self.DEFAULT_SPEED)
        self.paused = False

    # ------------------------------------------------------------------
    # Reading the time
    # ------------------------------------------------------------------

    @property
    def speed(self):
        return self.SPEEDS[self.speed_index]

    @property
    def now_utc(self):
        return self.start_utc + timedelta(seconds=self.elapsed_seconds)

    @property
    def now(self):
        """Local date and time (aware), e.g. 2026-06-21 06:16 EDT."""
        return self.now_utc.astimezone(self.zone)

    @property
    def day(self):
        """Day number since the start (Day 1 = the start date)."""
        start_date = self.start_utc.astimezone(self.zone).date()
        return (self.now.date() - start_date).days + 1

    @property
    def time_text(self):
        return self.now.strftime("%H:%M:%S")

    @property
    def date_text(self):
        return self.now.strftime("%a %d %b %Y")

    @property
    def zone_text(self):
        return self.now.tzname()          # "EDT" or "EST"

    @property
    def hour(self):
        """Local time as decimal hours, e.g. 13.5 = 1:30 pm."""
        now = self.now
        return now.hour + now.minute / 60.0 + now.second / 3600.0

    # ------------------------------------------------------------------
    # Changing the time
    # ------------------------------------------------------------------

    def update(self, real_seconds):
        if not self.paused:
            self.elapsed_seconds += real_seconds * self.speed

    def toggle_pause(self):
        self.paused = not self.paused

    def slower(self):
        self.speed_index = max(0, self.speed_index - 1)

    def faster(self):
        self.speed_index = min(len(self.SPEEDS) - 1, self.speed_index + 1)

    def reset(self):
        """Back to the start time (keeps speed and pause)."""
        self.elapsed_seconds = 0.0

    def jump_to(self, local_time):
        """Set the clock to a local wall-clock time (naive = local zone)."""
        if local_time.tzinfo is None:
            local_time = local_time.replace(tzinfo=self.zone)
        self.elapsed_seconds = (local_time.astimezone(timezone.utc) - self.start_utc).total_seconds()

    def shift_days(self, days):
        """Same wall-clock time, another day (handles daylight-saving days)."""
        wall = self.now.replace(tzinfo=None) + timedelta(days=days)
        self.jump_to(wall)

    def shift_months(self, months):
        """Same day-of-month and time, another month (clamped: Jan 31 + 1 -> Feb 28)."""
        now = self.now.replace(tzinfo=None)
        index = now.month - 1 + months
        year, month = now.year + index // 12, index % 12 + 1
        day = min(now.day, calendar.monthrange(year, month)[1])
        self.jump_to(now.replace(year=year, month=month, day=day))
