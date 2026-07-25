"""How much of the car's grip the driver actually used.

Everything in `metrics.py` asks "what did the driver do, compared to their own best
lap". This module asks a different question — "what could the car have done" — and it
needs no reference lap to answer it. That matters because comparing a driver against
themselves has a ceiling: a mistake made on *every* lap is in the reference too, so it
cancels out and is never mentioned. Grip usage is the one measure here that stays
true on the driver's fastest lap.

The physics is the traction circle: a tyre has one grip budget shared between turning
and braking, so the meaningful quantity is the combined vector, not either axis alone.
See `docs/driving-principles.md` §1 for the sources and the measured numbers.

Three things about real data shape this module, all verified against a recorded Spa
session rather than assumed:

1. **The envelope is not a circle.** That car brakes at ~2.0 g but accelerates at
   ~0.8 g, because acceleration is limited by engine power and not by the tyres. A
   symmetric circle would report "you never use the grip available on exit" in every
   corner of every lap — true of the arithmetic, useless as advice, since the grip it
   refers to cannot be reached.
2. **Low-speed frames must be excluded from the measurement.** Raw telemetry from the
   same session contains 12 g lateral and 16 g braking. Every one of those occurs
   below `MIN_SPEED`, where the car is being reset or spawned rather than driven.
   Above that floor nothing in the session exceeds 3 g.
3. **The limit is a percentile, not the maximum.** The maximum is one unrepeatable
   frame. A high percentile is a limit the driver reached again and again, which also
   makes readings above 1.0 informative rather than noise: those are lock-ups and
   slides, where the tyre was asked for more than it had.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from race_master.core.lap import Lap

G = 9.81

MIN_SPEED = 15.0
"""m/s. Frames slower than this do not contribute to the measured envelope.

Not a rounded guess: below it a recorded session contains accelerations of 12–16 g,
which are pit resets and spawns rather than driving, and they would inflate the
envelope so far that every corner scored as barely using any grip."""

ENVELOPE_PERCENTILE = 99.5
"""Where to put the limit. High enough to ignore a single freak sample, low enough
that the driver demonstrably reached it more than once."""

AT_LIMIT = 0.9
"""Fraction of the envelope that counts as "on the limit" for `at_limit_fraction`."""

MIN_SAMPLES = 100
"""Driving frames below which no envelope is reported at all. A percentile over a
handful of samples is not a limit, it is whatever happened to be in the handful."""


@dataclass(frozen=True)
class GripEnvelope:
    """What the car was seen to be capable of, in m/s².

    Measured from the driver's own laps, so it is a floor on the car's true capability,
    never an overestimate — if the driver has not yet braked at the tyres' limit, the
    envelope will say so and grip usage will flatter them. That is the honest failure
    direction: better to under-claim the car's potential than to invent it.
    """

    lateral: float
    braking: float
    """Stored as a positive magnitude, though the acceleration it bounds is negative."""

    acceleration: float
    """Much smaller than `braking` on a powerful car — this is the power limit, not a
    grip limit, and conflating the two is what makes a symmetric circle misleading."""

    samples: int
    """Frames above `MIN_SPEED` the estimate rests on. A small number means a short or
    slow session and an envelope that should not be trusted."""

    @property
    def lateral_g(self) -> float:
        return self.lateral / G

    @property
    def braking_g(self) -> float:
        return self.braking / G

    @property
    def acceleration_g(self) -> float:
        return self.acceleration / G


def _envelope_of(lateral: np.ndarray, longitudinal: np.ndarray) -> GripEnvelope | None:
    """Percentiles over samples already filtered to `MIN_SPEED`. `lateral` is magnitudes.

    Returns None rather than a degenerate envelope: dividing by a limit derived from a
    handful of frames produces confident nonsense, and a caller with no envelope can
    simply say nothing.
    """
    if len(lateral) < MIN_SAMPLES:
        return None

    decelerating, accelerating = longitudinal < 0, longitudinal > 0
    if not decelerating.any() or not accelerating.any():
        return None

    return GripEnvelope(
        lateral=float(np.percentile(lateral, ENVELOPE_PERCENTILE)),
        braking=float(np.percentile(-longitudinal[decelerating], ENVELOPE_PERCENTILE)),
        acceleration=float(np.percentile(longitudinal[accelerating], ENVELOPE_PERCENTILE)),
        samples=len(lateral),
    )


def envelope_from(laps: Sequence[Lap]) -> GripEnvelope | None:
    """Measure the grip envelope across one or more laps, or None if there is too little.

    A thin wrapper over `EnvelopeBuilder` on purpose: the live path accumulates and the
    offline path measures in one go, and routing both through the same code is what
    stops them drifting apart again.
    """
    builder = EnvelopeBuilder()
    for lap in laps:
        builder.add(lap)
    return builder.envelope


class EnvelopeBuilder:
    """Accumulates the grip envelope across a session, one completed lap at a time.

    Exists because the live and offline paths disagreed without it. `report.py`
    measures across every lap it loads, while the engine used to rebuild a
    `ReferenceLap` per personal best and so measured from a *single* lap. The
    envelopes differed by only ~2%, but that is enough to move corners across the
    `Thresholds.grip_used` line: the same lap scored 6 under-driven corners live and 5
    from `analyse`. A coach that answers differently depending on which tool you run is
    a coach nobody trusts.

    Only the filtered samples are kept — roughly 112 KB per lap — because a percentile
    needs the distribution, not a running maximum.
    """

    def __init__(self) -> None:
        self._lateral: list[np.ndarray] = []
        self._longitudinal: list[np.ndarray] = []

    def add(self, lap: Lap) -> None:
        driving = lap.speed > MIN_SPEED
        if not driving.any():
            return
        self._lateral.append(np.abs(lap.lateral_accel[driving]))
        self._longitudinal.append(lap.longitudinal_accel[driving])

    @property
    def envelope(self) -> GripEnvelope | None:
        """The envelope over every lap added so far, or None while there is too little.

        Recomputed on each call rather than cached: it is asked for once per lap, and a
        stale cache here would silently reintroduce exactly the disagreement this class
        exists to remove.
        """
        if not self._lateral:
            return None
        return _envelope_of(np.concatenate(self._lateral), np.concatenate(self._longitudinal))


def grip_usage(lap: Lap, envelope: GripEnvelope) -> np.ndarray:
    """Fraction of the available grip in use, per point on the distance grid.

    1.0 means the car was on the edge of what it has been seen to do; above 1.0 means
    it was asked for more, which is a slide rather than a mistake in the arithmetic.

    The longitudinal axis is scaled by whichever limit applies to the sign of the
    acceleration, which is what turns the symmetric circle of the textbook into the
    asymmetric ellipse the data actually shows.
    """
    longitudinal = np.where(
        lap.longitudinal_accel < 0.0,
        lap.longitudinal_accel / max(envelope.braking, 1e-6),
        lap.longitudinal_accel / max(envelope.acceleration, 1e-6),
    )
    return np.hypot(lap.lateral_accel / max(envelope.lateral, 1e-6), longitudinal)


def at_limit_fraction(usage: np.ndarray, threshold: float = AT_LIMIT) -> float:
    """Share of the lap spent at or near the grip limit.

    The single number that best summarises a lap without a reference to compare it
    to. On the first recorded session it came out very low, which is the honest state
    of an amateur lap and is invisible to any rule that only compares laps with each
    other.
    """
    return float(np.mean(usage >= threshold)) if len(usage) else 0.0
