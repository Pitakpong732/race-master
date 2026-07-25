"""Deterministic coaching rules.

Every tip here is produced by an explicit threshold comparison against the reference
lap's metrics. No model, no inference, no estimation — if a number appears in a tip,
a rule computed it.

If a language model is ever added to phrase these more naturally, it must sit
*after* this module, receive finished `CoachingTip` objects, and be allowed only to
reorder and rephrase. An LLM that computes its own numbers will produce confident,
fluent, wrong coaching, which is worse than silence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from race_master.analysis.corners import Corner
from race_master.analysis.metrics import EXIT_LOOKAHEAD, CornerMetrics
from race_master.coaching.tips import MS_TO_KMH, Cause, CoachingTip, TipKind
from race_master.core.delta import time_lost


@dataclass(frozen=True)
class Thresholds:
    """Tuned to be just above what a driver can reliably reproduce.

    Set these too tight and the overlay fires on lap-to-lap noise; drivers stop
    reading it after about two laps of that, which is a total loss of the product.
    """

    brake_point_m: float = 10.0
    apex_speed_ms: float = 1.0
    throttle_point_m: float = 12.0
    coast_time_s: float = 0.15
    exit_speed_ms: float = 1.0
    peak_brake_ratio: float = 0.9
    steering_ratio: float = 1.5
    min_time_lost: float = 0.03
    """Corners cheaper than this are ignored no matter how wrong they look.
    Being 'wrong' in a way that costs nothing is not worth a driver's attention."""

    grip_used: float = 0.85
    """Fraction of the traction circle below which a corner counts as under-driven.

    Not 1.0: nobody holds the absolute limit through a whole corner, and a rule that
    demanded it would fire on every corner of every lap and mean nothing."""

    flat_out_throttle: float = 0.95
    """Mean throttle above which a corner is taken flat, and unused grip is unreachable.

    Verified against the first real session: at Spa the driver was at 1.00 throttle
    through corners 9 and 10, whose grip-limited speeds (77.6 and 74.8 m/s) are both
    higher than the fastest the car was ever seen to go (69.9 m/s). Grip usage there
    reads 44–62%, and without this gate the coach would spend every lap telling the
    driver to carry more speed through a corner they are already flat through."""

    trail_brake_m: float = 10.0
    """Metres of brake-and-steering overlap below which a corner counts as having no
    trail braking at all."""

    trail_brake_radius: float = 80.0
    """Only corners tighter than this are judged on trail braking.

    The sources are explicit that trail braking belongs in slow corners, where it helps
    the car rotate, and that fast corners want much less of it. Telling a driver to
    trail brake into Blanchimont would be confidently wrong, so the rule declines to
    look at corners it has no business judging."""


def evaluate_corner(
    current: CornerMetrics,
    reference: CornerMetrics,
    lost: float,
    thresholds: Thresholds,
) -> list[CoachingTip]:
    tips: list[CoachingTip] = []

    def add(cause: Cause, magnitude: float) -> None:
        tips.append(
            CoachingTip(
                corner_number=current.corner_number,
                cause=cause,
                magnitude=magnitude,
                time_lost=lost,
            )
        )

    if current.brake_point is not None and reference.brake_point is not None:
        offset = current.brake_point - reference.brake_point
        if offset < -thresholds.brake_point_m:
            add(Cause.BRAKE_EARLY, abs(offset))
        elif offset > thresholds.brake_point_m:
            add(Cause.BRAKE_LATE, offset)

    if (
        reference.peak_brake > 0.2
        and current.peak_brake < reference.peak_brake * thresholds.peak_brake_ratio
    ):
        add(Cause.UNDER_BRAKING, 100.0 * current.peak_brake / reference.peak_brake)

    speed_deficit = reference.min_speed - current.min_speed
    if speed_deficit > thresholds.apex_speed_ms:
        add(Cause.APEX_SLOW, speed_deficit * MS_TO_KMH)

    if current.throttle_on_distance is not None and reference.throttle_on_distance is not None:
        late = current.throttle_on_distance - reference.throttle_on_distance
        if late > thresholds.throttle_point_m:
            add(Cause.THROTTLE_LATE, late)

    extra_coast = current.coast_time - reference.coast_time
    if extra_coast > thresholds.coast_time_s:
        add(Cause.COASTING, current.coast_time)

    exit_deficit = reference.exit_speed - current.exit_speed
    if exit_deficit > thresholds.exit_speed_ms:
        add(Cause.EXIT_SLOW, exit_deficit * MS_TO_KMH)

    if reference.steering_corrections > 1e-6:
        ratio = current.steering_corrections / reference.steering_corrections
        if ratio > thresholds.steering_ratio:
            add(Cause.ROUGH_STEERING, ratio)

    return tips


def evaluate_technique(
    corner: Corner,
    current: CornerMetrics,
    thresholds: Thresholds,
) -> list[CoachingTip]:
    """Judge a corner against the car, with no reference lap involved.

    Deliberately takes no `reference` argument. That is the entire point: these rules
    still fire on the driver's fastest lap of the session, where every rule in
    `evaluate_corner` has by construction gone quiet.

    `time_lost` is left None throughout — see `CoachingTip.time_lost` for why a number
    is not invented here.
    """
    tips: list[CoachingTip] = []

    # Unused grip only counts as a mistake if it was reachable. A corner taken flat is
    # limited by engine power, and no amount of commitment turns that into lap time.
    if (
        current.grip_used is not None
        and current.grip_used < thresholds.grip_used
        and current.mean_throttle < thresholds.flat_out_throttle
    ):
        tips.append(
            CoachingTip(
                corner_number=current.corner_number,
                cause=Cause.GRIP_UNUSED,
                magnitude=100.0 * current.grip_used,
            )
        )

    # A corner with no braking zone was taken flat, and there is nothing to trail.
    if (
        corner.min_radius < thresholds.trail_brake_radius
        and current.peak_brake > 0.2
        and current.trail_brake_distance < thresholds.trail_brake_m
    ):
        tips.append(
            CoachingTip(
                corner_number=current.corner_number,
                cause=Cause.NO_TRAIL_BRAKE,
                magnitude=current.trail_brake_distance,
            )
        )

    return tips


_TECHNIQUE_SEVERITY: dict[Cause, float] = {
    Cause.GRIP_UNUSED: -1.0,
    Cause.NO_TRAIL_BRAKE: -1.0,
}
"""Sign that turns each technique magnitude into "worse is larger" for ranking.

Both current causes report a quantity where *less* is worse, but that is a property of
these two rules and not a law, so the direction is stated per cause. A new technique
cause with no entry here raises `KeyError` the first time it fires, which is the loud
failure this table exists to produce — silently mis-ranking advice would not be noticed.
"""


def corner_cost(delta: np.ndarray, corner: Corner, spacing: float = 1.0) -> float:
    """Seconds a corner cost, from turn-in to `EXIT_LOOKAHEAD` past its exit.

    The window runs past the corner because that is where a corner's time actually
    shows up: a slow exit is paid for all the way down the following straight, and
    measuring only between turn-in and the exit point would credit it to the straight
    instead.

    One definition, used by both the rules and the report. They disagreed before —
    the report measured `[start, end]` and the rules `[start, end + lookahead]` — so a
    single run printed "worst: corner 6 -0.79s" directly above a tip for corner 6
    saying -0.99s.
    """
    end = min(len(delta) - 1, corner.end_index + int(EXIT_LOOKAHEAD / spacing))
    return time_lost(delta, corner.start_index, end)


def evaluate_lap(
    current: list[CornerMetrics],
    reference: list[CornerMetrics],
    corners: list[Corner],
    delta: np.ndarray,
    spacing: float = 1.0,
    thresholds: Thresholds | None = None,
) -> list[CoachingTip]:
    """Compare a whole lap, ranked by seconds lost.

    Ranking by time cost rather than by how large the error looks is what keeps the
    advice honest: braking 30m early into a slow hairpin may cost less than a
    fractionally slow exit onto the longest straight.
    """
    thresholds = thresholds or Thresholds()
    relative: list[CoachingTip] = []
    technique: list[CoachingTip] = []

    for corner, cur, ref in zip(corners, current, reference, strict=True):
        lost = corner_cost(delta, corner, spacing)
        # Only the relative rules are gated on time lost. Technique rules must run on
        # every corner, including the ones that lost nothing — on the reference lap
        # itself the delta is zero everywhere, and that is precisely the lap where
        # unused grip is the only thing left to say.
        if lost >= thresholds.min_time_lost:
            relative.extend(evaluate_corner(cur, ref, lost, thresholds))
        technique.extend(evaluate_technique(corner, cur, thresholds))

    relative.sort(key=lambda t: t.time_lost or 0.0, reverse=True)
    technique.sort(key=lambda t: _TECHNIQUE_SEVERITY[t.cause] * t.magnitude)
    # Relative first: "you were slower than usual here" is the more urgent reading, and
    # the two are never comparable — one is measured in seconds, the other is not.
    return relative + technique


class TipTracker:
    """Suppresses one-off mistakes.

    A driver who locks up once does not need to be told to change their braking
    technique — they need to be told when they do it *every* lap. A tip must survive
    `min_laps` consecutive laps before it is shown, and any lap where it does not
    recur resets the count.
    """

    def __init__(self, min_laps: int = 2, limit: int = 2, technique_limit: int = 1) -> None:
        self._min_laps = min_laps
        self._limit = limit
        self._technique_limit = technique_limit
        self._streaks: dict[tuple[int, Cause], int] = {}

    def update(self, tips: list[CoachingTip]) -> list[CoachingTip]:
        """Feed one lap's tips, get back the ones worth showing.

        Capped because a driver at racing speed cannot act on more than two or three
        things, and a long list gets ignored wholesale.

        The two kinds have separate quotas rather than sharing one. Relative tips
        arrive ranked by seconds and a bad lap can easily produce five of them for a
        single corner, which under one shared cap would push every technique tip off
        the screen for the whole session — and the technique tips are the only ones
        that say anything on a good lap.
        """
        seen = {tip.key for tip in tips}
        self._streaks = {key: n for key, n in self._streaks.items() if key in seen}
        for key in seen:
            self._streaks[key] = self._streaks.get(key, 0) + 1

        confirmed = [t for t in tips if self._streaks[t.key] >= self._min_laps]
        relative = [t for t in confirmed if t.kind is TipKind.RELATIVE][: self._limit]
        technique = [t for t in confirmed if t.kind is TipKind.TECHNIQUE][: self._technique_limit]
        return relative + technique
