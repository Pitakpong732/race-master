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
from race_master.analysis.grip import GripEnvelope, grip_usage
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

TRAIL_LOCK_FRACTION = 0.25
"""Share of a corner's own peak steering that counts as "turned in".

Relative to the corner rather than absolute because the lock a corner needs varies by
an order of magnitude — 0.72 at Spa's La Source against 0.07 at Blanchimont — and a
fixed angle would call every fast corner a straight. Same reasoning that puts
`corners.py` on curvature instead of steering angle.

Confirmed only against one four-lap session so far. Treat it as provisional."""

STEERING_DEADBAND = 0.02
"""Absolute steering below which the car is not turned in at all, whatever the corner.

Chosen from data: the least-steered corner in the recorded Spa lap peaks at 0.067, so
this sits a factor of three below anything real, while a trace made purely of sensor
jitter scores zero metres. Raising it to 0.05 starts eating genuine trail braking
(Pouhon drops from 56 m to 13 m), which is how the ceiling was found."""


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

    mean_throttle: float
    """Average throttle through the corner body.

    Near 1.0 means the corner was taken flat, and therefore that whatever grip went
    unused there was unreachable: the car was limited by engine power, not by the
    tyres. Kept as a plain measurement — deciding what it *means* belongs to the rules."""

    trail_brake_distance: float
    """Metres braked while steering was still winding on.

    The textbook definition of trail braking: brake pressure and steering angle
    overlapping instead of happening in sequence. Near zero in a corner with a real
    braking zone means the brake was released before turn-in, which throws away the
    front grip that the weight transfer had just created."""

    grip_used: float | None = None
    """90th percentile of the traction-circle fraction used through the corner, or
    None when no `GripEnvelope` was supplied.

    p90 rather than the mean because the window deliberately spans the approach and
    the exit, where the car is straight and using little of anything — averaging over
    those drags every corner toward the same unremarkable number."""


def _first_index(mask: np.ndarray, start: int, stop: int) -> int | None:
    hits = np.flatnonzero(mask[start:stop])
    return int(start + hits[0]) if len(hits) else None


def _trail_brake_distance(lap: Lap, start: int, apex: int, spacing: float) -> float:
    """Metres where the brake is still on *and* the car is meaningfully turned in.

    Measured from turn-in to the apex, the only stretch where the two are supposed to
    overlap, and on absolute steering so it reads the same in a left and a right hander.

    Deliberately built without a derivative. The obvious formulation — "brake on while
    steering is *increasing*" — asks for the sign of `diff(|steering|)`, and on real
    telemetry that is positive at 49% of grid points. It is a coin flip, so the metric
    it produces is half the braking zone regardless of how the driver drove: 16 m of
    "trail braking" at La Source on a lap where the brake was fully released before
    turn-in. Differentiating a noisy channel amplifies the noise; thresholding it does
    not.

    Both gates are needed. The fraction alone is scale-invariant, so a trace made
    entirely of jitter still has a quarter of its samples above a quarter of its own
    peak; the deadband is what makes "barely turned at all" read as zero.

    Known blind spot: a corner whose apex is its first sample — a fast kink where the
    speed minimum is at entry — has no entry window and always measures 0 m. Those are
    excluded from `Cause.NO_TRAIL_BRAKE` today by `Thresholds.trail_brake_radius`, but
    only incidentally, so loosening that radius would start reporting them as mistakes.
    """
    if apex <= start:
        return 0.0
    window = slice(start, apex + 1)
    steering = np.abs(lap.steering[window])
    gate = max(TRAIL_LOCK_FRACTION * float(steering.max()), STEERING_DEADBAND)
    return float(np.count_nonzero((steering > gate) & (lap.brake[window] > BRAKE_ON)) * spacing)


def corner_metrics(lap: Lap, corner: Corner, envelope: GripEnvelope | None = None) -> CornerMetrics:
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

    grip_used = None
    if envelope is not None:
        grip_used = float(np.percentile(grip_usage(lap, envelope)[window], 90))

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
        mean_throttle=float(np.mean(lap.throttle[body])),
        trail_brake_distance=_trail_brake_distance(
            lap, corner.start_index, corner.apex_index, spacing
        ),
        grip_used=grip_used,
    )


def analyse(
    lap: Lap, corners: list[Corner], envelope: GripEnvelope | None = None
) -> list[CornerMetrics]:
    """Per-corner metrics. Without an `envelope`, `grip_used` is left None rather than
    guessed — a caller with no measured limits cannot be told how much grip went unused."""
    return [corner_metrics(lap, c, envelope) for c in corners]
