"""The only place that looks at a clock: to wait for others, and to say how long a job takes. No picture knows the time
of day, so nothing here may be used by what paints."""

import sys
import time
from time import monotonic, sleep
from time import time_ns as time_ns


def publish(work, target, patience=60.0, step=0.25):
    """Give something finished its name. Windows refuses that while a virus scanner still reads what is new in it."""
    until = monotonic() + patience
    while True:
        try:
            return work.replace(target)
        except PermissionError:
            if monotonic() > until:
                raise
            sleep(step)


def atomic_replace(work, target):
    """Keep the wait for a locked optional cache entry short."""
    return publish(work, target, patience=2.0, step=0.05)


class Pace:
    """How fast a long job goes. total: its frames, done: those that an earlier run has finished."""

    def __init__(self, total=0, done=0):
        self.total, self.done, self.new, self.began = total, done, 0, time.perf_counter()

    def seconds(self):
        return round(time.perf_counter() - self.began, 1)

    def step(self):
        """One more frame. Says how long the rest takes, after the first one and then after every tenth."""
        self.done, self.new = self.done + 1, self.new + 1
        if self.new == 1 or self.new % 10 == 0:
            each = (time.perf_counter() - self.began) / self.new
            left = (self.total - self.done) * each / 60
            print(
                f"{self.done}/{self.total}: {each:.1f} s a frame, {left:.0f} min left", file=sys.stderr, flush=True
            )
