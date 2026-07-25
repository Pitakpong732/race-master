"""Per-corner metrics — the numbers a driving coach actually reads.

Each one is chosen because it maps to a *correctable action*. "You were 0.3s slower"
is not coachable; "you released the brake 20m early" is. Anything added here should
pass the same test.

All metrics are computed over a window that extends before the corner (to catch the
braking zone) and after it (to catch the exit onto the following straight), because
that is where the corner's time is really won and lost.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from race_master.analysis.corners import Corner
from race_master.core.lap import Lap

BRAKE_ON = 0.08
"""Pedal fraction that counts as "braking". Above sensor noise, below a real dab."""

BRAKE_OFF = 0.05
THROTTLE_ON = 0.5
COAST_THRESHOLD = 0.05

BRAKING_LOOKBACK = 250.0
"""Metres before turn-in to search for the brake point. Longer than the heaviest
braking zone on any circuit, so the search never truncates a genuinely early brake."""

EXIT_LOOKAHEAD = 120.0


@dataclass(frozen=True)
class CornerMetrics:
    corner_number: int
    brake_point: float | None
    """Track distance where braking began. None if the corner is flat-out."""

    peak_brake: float
    brake_release_rate: float
    """Pedal fraction released per metre. Low = long trail brake, high = snap release."""

    min_speed: float
    min_speed_distance: float
    """Where the apex actually happened. Earlier than the reference means the driver
    hit the apex early and will run wide on exit."""

    throttle_on_distance: float | None
    coast_time: float
    """Seconds spent on neither pedal. Almost always pure loss."""

    steering_corrections: float
    """Std-dev of steering *rate*. Measures fighting the car, not how much lock was used."""

    entry_speed: float
    exit_speed: float


def _first_index(mask: np.ndarray, start: int, stop: int) -> int | None:
    hits = np.flatnonzero(mask[start:stop])
    return int(start + hits[0]) if len(hits) else None


def corner_metrics(lap: Lap, corner: Corner) -> CornerMetrics:
    spacing = float(lap.distance[1] - lap.distance[0])
    n = len(lap.distance)
    search_start = max(0, corner.start_index - int(BRAKING_LOOKBACK / spacing))
    exit_end = min(n - 1, corner.end_index + int(EXIT_LOOKAHEAD / spacing))

    brake_idx = _first_index(lap.brake > BRAKE_ON, search_start, corner.apex_index + 1)
    brake_point = float(lap.distance[brake_idx]) if brake_idx is not None else None

    braking = slice(search_start, corner.apex_index + 1)
    peak_brake = float(np.max(lap.brake[braking])) if corner.apex_index >= search_start else 0.0

    release_rate = 0.0
    if brake_idx is not None and peak_brake > BRAKE_ON:
        peak_idx = search_start + int(np.argmax(lap.brake[braking]))
        off_idx = _first_index(lap.brake < BRAKE_OFF, peak_idx, exit_end)
        if off_idx is not None and off_idx > peak_idx:
            release_rate = peak_brake / ((off_idx - peak_idx) * spacing)

    body = slice(corner.start_index, corner.end_index + 1)
    min_offset = int(np.argmin(lap.speed[body]))
    min_idx = corner.start_index + min_offset

    throttle_idx = _first_index(lap.throttle > THROTTLE_ON, min_idx, exit_end)

    window = slice(corner.start_index, exit_end + 1)
    coasting = (lap.throttle[window] < COAST_THRESHOLD) & (lap.brake[window] < COAST_THRESHOLD)
    dt = np.diff(lap.time[corner.start_index : exit_end + 2])
    coast_time = float(np.sum(dt[: len(coasting)][coasting[: len(dt)]]))

    steering_rate = np.diff(lap.steering[window]) / spacing

    return CornerMetrics(
        corner_number=corner.number,
        brake_point=brake_point,
        peak_brake=peak_brake,
        brake_release_rate=release_rate,
        min_speed=float(lap.speed[min_idx]),
        min_speed_distance=float(lap.distance[min_idx]),
        throttle_on_distance=float(lap.distance[throttle_idx])
        if throttle_idx is not None
        else None,
        coast_time=coast_time,
        steering_corrections=float(np.std(steering_rate)),
        entry_speed=float(lap.speed[corner.start_index]),
        exit_speed=float(lap.speed[exit_end]),
    )


def analyse(lap: Lap, corners: list[Corner]) -> list[CornerMetrics]:
    return [corner_metrics(lap, c) for c in corners]
