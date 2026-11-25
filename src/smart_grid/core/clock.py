"""Simulation time: a real calendar date and time in the town's time zone.

The clock keeps UTC internally (physics such as the Sun's position needs it)
and shows local time on screen (with daylight saving: CDT in summer, CST in
winter, for Houston). At the default speed, 1 real minute = 1 simulated hour.

An optional earliest/latest moment keeps the clock inside the data being
replayed: time stops (and pauses) at the end instead of running past it.
"""

import calendar
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo


def short_zone_name(moment):
    """A time zone's abbreviation for an aware datetime: 'CDT' stays 'CDT'.

    Windows names the laptop's zone in full ('Eastern Standard Time'), so a
    name with spaces becomes its initials ('EST'). Other names, such as
    '+0530', are kept as they are."""
    name = moment.tzname() or ""
    if " " in name:
        return "".join(word[0] for word in name.split() if word[0].isalpha()).upper()
    return name


class SimulationClock:
    # Simulated seconds per real second. 60x: 1 real minute = 1 sim hour.
    SPEEDS = (1, 10, 60, 600, 3600)
    DEFAULT_SPEED = 60

    def __init__(self, start="2024-06-21 05:30", timezone_name="America/Chicago",
                 earliest=None, latest=None):
        self.zone = ZoneInfo(timezone_name)
        self.start_utc = self._to_utc(start)
        self.earliest_utc = self._to_utc(earliest) if earliest is not None else None
        self.latest_utc = self._to_utc(latest) if latest is not None else None
        self.elapsed_seconds = 0.0

        self.speed_index = self.SPEEDS.index(self.DEFAULT_SPEED)
        self.paused = False

    def _to_utc(self, moment):
        """A string or datetime (naive = local zone) as an aware UTC datetime."""
        if isinstance(moment, str):
            moment = datetime.fromisoformat(moment)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=self.zone)
        return moment.astimezone(timezone.utc)

    def _keep_in_range(self):
        """Stay between earliest and latest; reaching the end pauses the clock."""
        now = self.now_utc
        if self.earliest_utc is not None and now < self.earliest_utc:
            self.elapsed_seconds = (self.earliest_utc - self.start_utc).total_seconds()
        if self.latest_utc is not None and now >= self.latest_utc:
            self.elapsed_seconds = (self.latest_utc - self.start_utc).total_seconds()
            self.paused = True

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
        return self.now.tzname()          # "CDT" or "CST" in Houston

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
            self._keep_in_range()

    def toggle_pause(self):
        self.paused = not self.paused

    def slower(self):
        self.speed_index = max(0, self.speed_index - 1)

    def faster(self):
        self.speed_index = min(len(self.SPEEDS) - 1, self.speed_index + 1)

    def reset(self):
        """Back to the start time (keeps speed and pause)."""
        self.elapsed_seconds = 0.0

    def restart(self, start, earliest=None, latest=None):
        """Start over from a new moment, with new limits (None = no limit), at the
        default speed and running. Used when the app changes mode: REPLAY restarts
        at the first recorded hour inside the data, LIVE at the laptop's clock with
        no limits. RESET then comes back to this new start."""
        self.start_utc = self._to_utc(start)
        self.earliest_utc = self._to_utc(earliest) if earliest is not None else None
        self.latest_utc = self._to_utc(latest) if latest is not None else None
        self.elapsed_seconds = 0.0
        self.speed_index = self.SPEEDS.index(self.DEFAULT_SPEED)
        self.paused = False
        self._keep_in_range()

    @property
    def at_latest(self):
        """True once the clock has reached its latest moment (the end of the data)."""
        return self.latest_utc is not None and self.now_utc >= self.latest_utc

    def jump_to(self, local_time):
        """Set the clock to a local wall-clock time (naive = local zone)."""
        if local_time.tzinfo is None:
            local_time = local_time.replace(tzinfo=self.zone)
        self.elapsed_seconds = (local_time.astimezone(timezone.utc) - self.start_utc).total_seconds()
        self._keep_in_range()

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
