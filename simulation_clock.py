class SimulationClock:
    SPEEDS = (1, 10, 60)

    def __init__(self):
        # Start at noon on Day 1.
        self.start_seconds = 12 * 60 * 60
        self.elapsed_seconds = 0.0

        self.speed_index = 2
        self.paused = False

    @property
    def speed(self):
        return self.SPEEDS[self.speed_index]

    @property
    def total_seconds(self):
        return self.start_seconds + self.elapsed_seconds

    @property
    def day(self):
        return int(self.total_seconds // 86400) + 1

    @property
    def time_text(self):
        seconds_today = int(self.total_seconds) % 86400

        hours = seconds_today // 3600
        minutes = (seconds_today % 3600) // 60
        seconds = seconds_today % 60

        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def update(self, real_seconds):
        if not self.paused:
            self.elapsed_seconds += real_seconds * self.speed

    def toggle_pause(self):
        self.paused = not self.paused

    def slower(self):
        self.speed_index = max(0, self.speed_index - 1)

    def faster(self):
        self.speed_index = min(
            len(self.SPEEDS) - 1,
            self.speed_index + 1,
        )

    def reset(self):
        # Keep the selected speed and pause state.
        self.elapsed_seconds = 0.0