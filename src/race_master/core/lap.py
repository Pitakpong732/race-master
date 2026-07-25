"""Turning a stream of frames into comparable laps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from race_master.core.distance import DEFAULT_SPACING, distance_grid, monotonic, resample
from race_master.telemetry.frame import TelemetryFrame
from race_master.telemetry.source import TelemetrySource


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

    Laps that do not cover most of the track are dropped. That silently discards
    out-laps, in-laps, and any lap where the driver went off and reset — all of
    which would otherwise poison a reference lap or produce nonsense coaching.
    """

    def __init__(
        self,
        track_length: float,
        spacing: float = DEFAULT_SPACING,
        min_coverage: float = 0.9,
    ) -> None:
        self._track_length = track_length
        self._grid = distance_grid(track_length, spacing)
        self._min_coverage = min_coverage
        self._buffer: list[TelemetryFrame] = []
        self._crossed = False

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
        if len(frames) < 2:
            return None

        distance = monotonic(np.array([f.lap_distance for f in frames]))
        covered = distance[-1] - distance[0]
        if covered < self._min_coverage * self._track_length:
            return None

        elapsed = np.array([f.elapsed_time for f in frames])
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


def laps_from(source: TelemetrySource, spacing: float = DEFAULT_SPACING) -> list[Lap]:
    """Drain a source into completed laps.

    The final lap is never emitted: a lap is only complete once the car crosses the
    line again, and there is no frame after the last one to prove that happened.
    """
    recorder = LapRecorder(source.session.track_length, spacing)
    return [lap for frame in source if (lap := recorder.push(frame)) is not None]
