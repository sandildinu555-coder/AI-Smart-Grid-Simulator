"""The app's run modes: REPLAY, LIVE and (later) SCENARIO.

REPLAY    The recorded Houston hours (the Dream City dataset): real weather,
          real electricity, and the data center's formula. It always starts
          at dream_city/settings/city.yaml simulation.replay_start (the first recorded hour,
          2022-01-01 00:00) and pauses at the end of the data. No weather
          sliders: a recording can't be changed.
LIVE      Starts at the laptop's clock, now. The weather is a generated year
          (the weather LSTM by default; analog days with --generator analog),
          the electricity comes from the demand model (houses + businesses)
          and the data center's formula.
SCENARIO  Coming soon (the button is shown, disabled).

Neither mode has weather sliders any more (Stage 7A). WHY: you can't change
the weather of a running grid. The real city always runs on its own weather;
"what if it were cloudier?" is asked on a COPY of the world, from the Graphs
tab's CONTROLS window (Stage 7B), and never reaches this engine.

ModeController owns the simulation clock, so the whole mode logic is engine
side and testable without a window. The app only draws and forwards clicks.
Engine side: never imports Pygame.
"""

from __future__ import annotations

from datetime import datetime, timezone

from dream_city.time_and_sky.simulation_clock import SimulationClock, short_zone_name
from dream_city.weather.weather_generator import GeneratedWeather, load_weather_generator

REPLAY, LIVE, SCENARIO = "replay", "live", "scenario"
GENERATOR_NAMES = {"lstm": "LSTM", "analog": "analog days"}


def day_text(moment) -> str:
    """'1 Jan 2022' (no leading zero, works on Windows too)."""
    return f"{moment.day} {moment:%b %Y}"


class ModeController:
    """Which mode the app is in, and its clock.

    engine          a VirtualCityEngine (starts in replay mode)
    live            the LiveWeather the app draws (it follows the engine's weather)
    replay_start    where REPLAY starts: an aware datetime (config simulation.replay_start)
    generator_kind  LIVE's weather: "lstm" (default) or "analog"
    generator       a ready GeneratedWeather to use instead of loading one (tests)
    busy(message)   called just before a slow step, so the app can show "please wait"
    now()           the laptop's clock as an aware datetime (tests can pass their own)
    """

    def __init__(self, engine, live, replay_start, generator_kind="lstm", generator=None,
                 busy=None, now=None):
        if generator_kind not in GENERATOR_NAMES:
            raise ValueError(f"generator_kind must be one of {sorted(GENERATOR_NAMES)}, got {generator_kind!r}")
        self.engine, self.live = engine, live
        self.replay_start = replay_start
        self.generator_kind = generator_kind
        self.generator: GeneratedWeather | None = generator
        self.busy = busy or (lambda message: None)
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.clock = SimulationClock(replay_start, engine.site.timezone)
        self.mode = None
        self.notice = None            # a message for the footer (e.g. a missing model), or None
        self.start_replay()

    # ------------------------------------------------------------------ switching mode

    @property
    def generator_name(self):
        return GENERATOR_NAMES[self.generator_kind]

    def start_replay(self):
        """REPLAY from the first recorded hour, inside the data, on the recorded weather."""
        self.engine.set_mode("replay")
        self._real_weather_only()
        replay = self.engine.replay
        self.clock.restart(self.replay_start, earliest=replay.first_hour_utc, latest=replay.last_moment_utc)
        self.live.base = self.engine.base_weather()
        self.mode = REPLAY
        self.notice = None
        return True

    def start_live(self):
        """LIVE from the laptop's clock, on generated weather. False (with a notice)
        if a model it needs isn't trained yet; the app then stays where it was."""
        if self.engine.demand_model is None:
            self.notice = "LIVE needs the demand model: run  python dream_city/electricity_use/train_electricity_demand_mlp.py"
            return False
        if self.generator is None:
            self.busy(f"Loading the {self.generator_name} weather generator...")
            try:
                self.generator = load_weather_generator(self.engine.table, self.engine.site,
                                                        kind=self.generator_kind,
                                                        clear_w_m2=self.engine.replay.clear_w_m2)
            except FileNotFoundError:
                self.notice = ("The weather LSTM isn't trained yet: run  python dream_city/weather/train_weather_lstm.py"
                               "  (or start with  --generator analog)")
                return False
        now = self.now()
        self.engine.use_generator(self.generator)
        self._prepare_year(now)
        self.engine.set_mode("generate")
        self._real_weather_only()
        self.clock.restart(now)                       # no earliest / latest: today has no end of data
        self.live.base = self.engine.base_weather()   # the drawn weather follows the generated year
        self.mode = LIVE
        self.notice = None
        return True

    def _prepare_year(self, when_utc):
        """Generate the year holding `when_utc` before a frame needs it (with a message)."""
        year = GeneratedWeather.year_of(when_utc)
        if not self.generator.has_year(year):
            self.busy(f"Writing {self.generator_name} weather for {year}…")
            self.generator.year(year)

    # ------------------------------------------------------------------ every frame

    def update(self, real_seconds):
        """Advance the clock. Returns the moment now (UTC)."""
        self.clock.update(real_seconds)
        now_utc = self.clock.now_utc
        if self.mode == LIVE:
            self._prepare_year(now_utc)          # the clock may have run into a new year
        return now_utc

    def _real_weather_only(self):
        """No weather override on the real city, and the drawn weather on AUTO.
        WHY on every mode change: the real grid must run on its own weather only;
        a what-if changes a copy (bridge/control_room/what_if.py), never this engine."""
        self.live.controls.reset()
        self.engine.clear_overrides()

    # ------------------------------------------------------------------ what the app shows

    @property
    def end_of_data(self):
        """REPLAY has reached the last recorded hour (the clock pauses there)."""
        return self.mode == REPLAY and self.clock.at_latest

    @property
    def label(self):
        """The short label under the app's title."""
        if self.mode == LIVE:
            return f"LIVE · {self.generator_name} weather"
        return "REPLAY · recorded Houston data"

    @property
    def note(self):
        """One line that says where this mode's numbers come from."""
        if self.mode == LIVE:
            return f"LIVE: continues from the current time. Weather generated by the {self.generator_name}."
        replay = self.engine.replay
        zone = self.clock.zone
        first = replay.first_hour_utc.astimezone(zone)
        last = replay.last_moment_utc.astimezone(zone)
        return f"REPLAY: recorded Houston data, {day_text(first)} – {day_text(last)}."

    def time_texts(self):
        """(main text, Houston text or None) for the header.

        REPLAY: Houston's date and time (the data is Houston's).
        LIVE:   the laptop's local date and time and zone, plus Houston's time
                for the same moment (the sun and the sky are Houston's)."""
        clock = self.clock
        if self.mode != LIVE:
            return f"{clock.date_text}  |  {clock.time_text} {clock.zone_text}", None
        laptop = clock.now_utc.astimezone()         # the laptop's zone, daylight saving included
        main = f"{laptop:%a %d %b %Y}  |  {laptop:%H:%M:%S} {short_zone_name(laptop)}"
        return main, f"Houston: {clock.now:%H:%M} {clock.zone_text}"
