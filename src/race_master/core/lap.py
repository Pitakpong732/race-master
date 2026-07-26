"""Turning a stream of frames into comparable laps."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from race_master.core.distance import DEFAULT_SPACING, distance_grid, monotonic, resample
from race_master.telemetry.frame import TelemetryFrame
from race_master.telemetry.source import TelemetrySource

MIN_RACING_SPEED = 5.0
"""m/s (18 km/h). Below this the car is stopped, crawling, or in the pit box.

Not a close call: the slowest point of any lap in the Spa recordings is 12.7 m/s, and
no circuit has a corner near 5 m/s. This is a floor under all driving, not a threshold
between fast and slow driving — the moment it needs tuning per track, it is wrong.
"""

MAX_STOPPED_TIME = 0.5
"""Seconds under `MIN_RACING_SPEED` a lap may hold and still count.

Measured, not guessed. Across sixteen real laps at Spa the ten clean ones hold exactly
0.0 seconds of it and the closest rejected lap holds 0.8, so this sits half a second
clear of both. It is non-zero rather than exact so that one torn frame reading zero
speed cannot discard a lap the driver actually drove.
"""


MIN_LAP_ATTEMPT = 0.01
"""Fraction of the track a buffer must cover before its drop is worth reporting.

Below this nobody attempted a lap — the line was simply detected twice for one
crossing. LMU increments `lap_number` two or three frames *before* `lap_distance`
wraps, so the counter fires the first detection and the wrap fires a second one over
a buffer holding only the stale-distance tail of the lap just finished.

That second detection has to keep happening: it is what clears those frames, and a
lap that began with a distance of 6971 m followed by 0.5 m would be flattened by
`monotonic` into nothing. Only the *reporting* is suppressed, and only here — filing
a rejection against every clean lap in a session would make the discard list useless
for the tuning it exists to serve.
"""


class LapRejected(Enum):
    """Why a crossing produced no lap.

    A reason rather than a bool because the driver is told which happened, and "you
    did not complete the lap" is the wrong thing to say to someone who just sat in
    the pit box. The wording itself stays in `coaching/tips.py` — nothing in `core/`
    holds a message.
    """

    COVERAGE = "coverage"
    STOPPED = "stopped"


@dataclass(frozen=True)
class Rejection:
    lap_number: int
    reason: LapRejected
    measurement: float
    """The number that failed the check: seconds stopped, or metres covered.

    Carried so `report.py` can show *why* a lap vanished while thresholds are being
    tuned. A rule that silently deletes a third of a session is not auditable.
    """


@dataclass(frozen=True)
class Lap:
    """A completed lap resampled onto the distance grid.

    Every array here has the same length as `distance`, indexed by metres along the
    track. Two `Lap`s from the same track are directly comparable element by element —
    that is the whole point of the type.
    """

    lap_number: int
    distance: np.ndarray
    time: np.ndarray
    """Seconds since crossing the line. `time[i]` is when the car reached `distance[i]`."""

    speed: np.ndarray
    throttle: np.ndarray
    brake: np.ndarray
    steering: np.ndarray
    lateral_accel: np.ndarray
    longitudinal_accel: np.ndarray
    """Positive = speeding up. Carried so that `analysis/grip.py` can measure how much
    of the tyres' combined grip was actually used; the two accelerations are only
    meaningful together."""

    @property
    def lap_time(self) -> float:
        return float(self.time[-1])

    def index_of(self, metres: float) -> int:
        """Grid index nearest a track position. Clamped, never wraps."""
        return int(np.clip(np.searchsorted(self.distance, metres), 0, len(self.distance) - 1))


class LapRecorder:
    """Buffers frames and emits a `Lap` each time the car crosses the line.

    Two kinds of lap are dropped here, and both would otherwise poison a reference
    lap or produce nonsense coaching:

    - laps that do not cover most of the track — out-laps, in-laps, and laps where
      the driver went off and reset;
    - laps the car *stopped* during. These pass the coverage check, because a trip
      through the pit box still covers the whole track, and they reach the line like
      any other lap. The Spa recordings hold a 4:03 pit lap and a 21:42 lap where the
      car was parked, both of which were analysed corner by corner and produced a
      screenful of advice about braking points nobody had attempted.

    Not covered: a pit lane driven straight through without stopping, since the
    limiter holds the car above `MIN_RACING_SPEED`. Catching that needs `mInPits`
    from the scoring buffer — a decision deferred, not overlooked.
    """

    def __init__(
        self,
        track_length: float,
        spacing: float = DEFAULT_SPACING,
        min_coverage: float = 0.9,
        min_racing_speed: float = MIN_RACING_SPEED,
        max_stopped_time: float = MAX_STOPPED_TIME,
    ) -> None:
        self._track_length = track_length
        self._grid = distance_grid(track_length, spacing)
        self._min_coverage = min_coverage
        self._min_racing_speed = min_racing_speed
        self._max_stopped_time = max_stopped_time
        self._buffer: list[TelemetryFrame] = []
        self._crossed = False
        self._rejected: LapRejected | None = None
        self.rejections: list[Rejection] = []
        """Every lap dropped so far, in order. Read by `report.py`."""

    @property
    def grid(self) -> np.ndarray:
        return self._grid

    @property
    def crossed_line(self) -> bool:
        """Whether the most recent `push` crossed the start/finish line.

        Distinct from `push` returning a `Lap`, because a crossing and a *usable* lap
        are different events: an out-lap, or one where the driver reset to the pits,
        ends at the line like any other and is then discarded for coverage. Callers
        holding per-lap state of their own — the engine's lap clock, for one — must
        reset on the crossing, not on the lap, or that state leaks into the next lap
        and every time measured against it is wrong.
        """
        return self._crossed

    @property
    def rejected(self) -> LapRejected | None:
        """Why the most recent crossing produced no lap, or None if it produced one.

        Only meaningful on a frame where `crossed_line` is true; between crossings it
        still holds the last answer, because nothing has happened to change it.
        """
        return self._rejected

    def push(self, frame: TelemetryFrame) -> Lap | None:
        """Feed one frame. Returns the completed lap on the frame that ends it."""
        completed = None
        self._crossed = bool(self._buffer) and self._crossed_line(frame)
        if self._crossed:
            completed = self._build()
            self._buffer = []
        self._buffer.append(frame)
        return completed

    def _crossed_line(self, frame: TelemetryFrame) -> bool:
        previous = self._buffer[-1]
        if frame.lap_number != previous.lap_number:
            return True
        # Fall back to a distance wrap: some sources bump lap_number a beat late,
        # and half a track length is far larger than any legitimate jitter.
        return frame.lap_distance < previous.lap_distance - self._track_length / 2

    def _build(self) -> Lap | None:
        frames = self._buffer
        self._rejected = None
        if len(frames) < 2:
            return None
        lap_number = frames[0].lap_number

        distance = monotonic(np.array([f.lap_distance for f in frames]))
        covered = float(distance[-1] - distance[0])
        if covered < self._min_coverage * self._track_length:
            if covered < MIN_LAP_ATTEMPT * self._track_length:
                return None
            return self._reject(lap_number, LapRejected.COVERAGE, covered)

        elapsed = np.array([f.elapsed_time for f in frames])
        speed = np.array([f.speed for f in frames])
        # Measured here, on the raw frames, and not four lines further down on the
        # distance grid: a stopped car covers no distance, so resampling collapses
        # every second of standing time into a single cell. The parked lap at Spa
        # holds 1135 seconds of it in the time domain and 0.4 seconds after the grid.
        intervals = np.diff(elapsed, prepend=elapsed[0])
        stopped = float(intervals[speed < self._min_racing_speed].sum())
        if stopped > self._max_stopped_time:
            return self._reject(lap_number, LapRejected.STOPPED, stopped)

        time = elapsed - elapsed[0]

        def column(name: str) -> np.ndarray:
            return resample(distance, np.array([getattr(f, name) for f in frames]), self._grid)

        return Lap(
            lap_number=frames[0].lap_number,
            distance=self._grid,
            time=resample(distance, time, self._grid),
            speed=column("speed"),
            throttle=column("throttle"),
            brake=column("brake"),
            steering=column("steering"),
            lateral_accel=column("lateral_accel"),
            longitudinal_accel=column("longitudinal_accel"),
        )

    def _reject(self, lap_number: int, reason: LapRejected, measurement: float) -> None:
        self._rejected = reason
        self.rejections.append(Rejection(lap_number, reason, measurement))
        return None


def laps_from(source: TelemetrySource, spacing: float = DEFAULT_SPACING) -> list[Lap]:
    """Drain a source into completed laps.

    The final lap is never emitted: a lap is only complete once the car crosses the
    line again, and there is no frame after the last one to prove that happened.
    """
    recorder = LapRecorder(source.session.track_length, spacing)
    return [lap for frame in source if (lap := recorder.push(frame)) is not None]
