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
from race_master.coaching.tips import MS_TO_KMH, Cause, CoachingTip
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
    lookahead = int(EXIT_LOOKAHEAD / spacing)
    tips: list[CoachingTip] = []

    for corner, cur, ref in zip(corners, current, reference, strict=True):
        end = min(len(delta) - 1, corner.end_index + lookahead)
        lost = time_lost(delta, corner.start_index, end)
        if lost < thresholds.min_time_lost:
            continue
        tips.extend(evaluate_corner(cur, ref, lost, thresholds))

    return sorted(tips, key=lambda t: t.time_lost, reverse=True)


class TipTracker:
    """Suppresses one-off mistakes.

    A driver who locks up once does not need to be told to change their braking
    technique — they need to be told when they do it *every* lap. A tip must survive
    `min_laps` consecutive laps before it is shown, and any lap where it does not
    recur resets the count.
    """

    def __init__(self, min_laps: int = 2, limit: int = 3) -> None:
        self._min_laps = min_laps
        self._limit = limit
        self._streaks: dict[tuple[int, Cause], int] = {}

    def update(self, tips: list[CoachingTip]) -> list[CoachingTip]:
        """Feed one lap's tips, get back the ones worth showing.

        Capped at `limit` because a driver at racing speed cannot act on more than
        two or three things, and a long list gets ignored wholesale.
        """
        seen = {tip.key for tip in tips}
        self._streaks = {key: n for key, n in self._streaks.items() if key in seen}
        for key in seen:
            self._streaks[key] = self._streaks.get(key, 0) + 1

        confirmed = [t for t in tips if self._streaks[t.key] >= self._min_laps]
        return confirmed[: self._limit]
