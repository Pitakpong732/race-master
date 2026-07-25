"""The wire format between the game and everything else.

`TelemetryFrame` is deliberately flat and small: it is created 60+ times a second,
and it is the only shape the rest of the codebase knows about. Adding a field here
means every `TelemetrySource` must be able to produce it.

Units are SI throughout (metres, seconds, m/s, m/s^2, radians). Conversion to
driver-facing units (km/h) happens in the overlay, never before.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SessionInfo:
    """Slow-changing context. Read once per session, not per frame."""

    track_name: str
    vehicle_name: str
    track_length: float
    """Metres. Used to build the distance grid and to detect lap wrap."""


@dataclass(frozen=True, slots=True)
class TelemetryFrame:
    elapsed_time: float
    """Seconds since session start. Monotonic; the only time base we trust."""

    lap_number: int
    lap_distance: float
    """Metres travelled along the track centreline. Resets to ~0 each lap.

    This is the field the entire analysis pipeline is built on. If a source
    cannot provide it accurately, the source is not usable.
    """

    speed: float
    throttle: float
    brake: float
    steering: float
    """-1 (full left) .. +1 (full right)."""

    gear: int
    rpm: float
    lateral_accel: float
    """Positive = turning left. Used for curvature, so the sign is load-bearing.

    This docstring said "accelerating right" until the convention was settled against
    a real lap (2026-07-25, Spa): `corners.py` calls positive curvature a left corner,
    and the detected map came out with La Source right, Pouhon and Blanchimont left —
    which is only true if positive is left. `synthetic.py` and `shared_memory` already
    agreed on that; this line was the outlier. Nothing in the code changed.
    """

    longitudinal_accel: float
