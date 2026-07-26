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
from enum import Enum

import numpy as np

from race_master.analysis.corners import Corner
from race_master.analysis.metrics import EXIT_LOOKAHEAD, CornerMetrics
from race_master.coaching.tips import MS_TO_KMH, Cause, CoachingTip, TipKind
from race_master.core.delta import time_lost


class Phase(Enum):
    """The half of a corner a cause belongs to.

    Every relative rule describes something the driver did either on the way in or on
    the way out, and those two halves routinely cost opposite amounts: a lap that
    gains 0.05 s braking into a corner and loses 0.23 s getting out of it is common,
    and charging both halves the corner's total says the entry was slow when it was
    quick.
    """

    ENTRY = "entry"
    EXIT = "exit"


_PHASE_OF: dict[Cause, Phase] = {
    Cause.BRAKE_EARLY: Phase.ENTRY,
    Cause.BRAKE_LATE: Phase.ENTRY,
    Cause.UNDER_BRAKING: Phase.ENTRY,
    Cause.ROUGH_STEERING: Phase.ENTRY,
    Cause.APEX_SLOW: Phase.ENTRY,
    Cause.THROTTLE_LATE: Phase.EXIT,
    Cause.COASTING: Phase.EXIT,
    Cause.EXIT_SLOW: Phase.EXIT,
}
"""Which half of the corner each cause is charged to, in causal order within each half.

The order is the order of the driver's actions, and it is what `root_causes` reads:
where you braked, then how hard, then how you turned, then the speed that came out of
it. Later entries are downstream of earlier ones. Steering roughness is filed under
entry because it is a cause of a slow apex rather than of a slow exit; the corner's
steering metric spans the whole corner, so that placement is a judgement, not a
measurement.

A relative cause missing from this table raises `KeyError` the first time it fires,
which is the loud failure a silent default would hide.
"""


@dataclass(frozen=True)
class Thresholds:
    """Tuned to be just above what a driver can reliably reproduce.

    Set these too tight and the overlay fires on lap-to-lap noise; drivers stop
    reading it after about two laps of that, which is a total loss of the product.

    "What a driver can reliably reproduce" is measurable, and now measured: across ten
    clean laps at Spa, every metric was compared against the same driver's fastest lap,
    giving the spread of one driver repeating one circuit in one car. Each threshold
    below sits at the **75th percentile** of that spread — the deviation is then
    unusual for them by construction, rather than unusual by assertion.

    Most of the numbers guessed against `synthetic.py` survived that test: brake point,
    throttle point, exit speed, peak brake and steering were already at or above the
    driver's p75. Two were not, and both were the ones with no driving action behind
    them — a floor in seconds and a fraction of a traction circle.

    One session, one driver, one car, one track. Re-measure before trusting these
    anywhere else; the method matters more than the numbers.
    """

    brake_point_m: float = 10.0
    """Measured p75 of |offset| = 11 m. The driver's brake point wanders that much
    lap to lap without anything being wrong."""

    apex_speed_ms: float = 1.2
    """Measured p75 = 1.17 m/s (4 km/h)."""

    throttle_point_m: float = 12.0
    """Measured p75 = 10.5 m. Left above it: the metric's spread is bimodal — nearly
    identical on most corners, tens of metres apart on the few where "on throttle" is
    genuinely ambiguous — so its upper percentiles describe those corners, not noise."""

    coast_time_s: float = 0.35
    """Measured p75 = 0.351 s, against 0.15 guessed from generated laps.

    The old value sat below the median, so a third of all corners were reported as
    coasting — including on laps a tenth of a second off the driver's best."""

    exit_speed_ms: float = 1.0
    """Measured p75 = 0.80 m/s."""

    peak_brake_ratio: float = 0.9
    """Measured p25 of the ratio = 0.924, so this fires on roughly the softest tenth."""

    steering_ratio: float = 1.5
    """Measured p75 = 1.25, p90 = 1.46."""

    min_time_lost: float = 0.20
    """Corners cheaper than this are ignored no matter how wrong they look.
    Being 'wrong' in a way that costs nothing is not worth a driver's attention.

    Raised from 0.03, which was inside the noise. On laps within a second of the
    reference — laps with essentially nothing wrong — the number of corner-halves
    clearing the gate went 5, 5, 5, 1, 2 at 0.10 s and 1, 2, 2, 1, 0 at 0.20 s. The
    first is an overlay talking through a clean lap; the second is one that speaks when
    something happened. A 0.34 s lap was drawing eleven criticisms before this."""

    grip_used: float = 0.80
    """Fraction of the traction circle below which a corner counts as under-driven.

    Not 1.0: nobody holds the absolute limit through a whole corner, and a rule that
    demanded it would fire on every corner of every lap and mean nothing.

    0.85 turned out to be exactly that rule: the measured median corner uses 0.859 of
    the envelope, so the old threshold sat on the median and fired on half of every
    lap — 4.7 times a lap, more than any other rule. 0.80 is the driver's p25. That
    this is calibrated against the driver, while the *rule* is deliberately about the
    car, is the compromise: what fraction of the envelope is reachable through a corner
    is a question about the car, and nothing here can answer it yet."""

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
    lost: dict[Phase, float],
    thresholds: Thresholds,
) -> list[CoachingTip]:
    """Every rule that fires for one corner, each charged to its half of it.

    `lost` is the seconds each half cost, not the corner's total. A cause whose half
    cost nothing produces no tip however wrong the number looks — being slow at the
    apex of a corner you nonetheless gained time entering is not a mistake, and it was
    reported as one until the halves were measured separately.
    """
    tips: list[CoachingTip] = []

    def add(cause: Cause, magnitude: float) -> None:
        cost = lost[_PHASE_OF[cause]]
        if cost < thresholds.min_time_lost:
            return
        tips.append(
            CoachingTip(
                corner_number=current.corner_number,
                cause=cause,
                magnitude=magnitude,
                time_lost=cost,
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


def phase_of(cause: Cause) -> Phase:
    """Which half of a corner a cause is charged to.

    Raises `KeyError` for a technique cause, which has no phase: those are judged
    against the car rather than against a stretch of a lap, and carry no seconds.
    """
    return _PHASE_OF[cause]


def _index(metres: float, spacing: float, length: int) -> int:
    return int(np.clip(round(metres / spacing), 0, length - 1))


def phase_windows(
    corners: list[Corner],
    reference: list[CornerMetrics],
    length: int,
    spacing: float = 1.0,
) -> list[dict[Phase, tuple[int, int]]]:
    """Where each half of each corner is measured, in grid indices.

    Taken from the *reference* lap and reused for every comparison, for the same
    reason corners are detected once: a window that moved with the driver's line would
    make two laps' numbers incomparable.

    Three choices here, each one a bug found by measuring:

    - **Entry opens at the reference's brake point, not at turn-in.** A braking
      mistake costs its time in the braking zone, which is *before* the corner. On the
      generated slow lap 0.43–0.59 s per corner was lost there and charged to no
      corner at all, while BRAKE_EARLY was handed the corner's total — seconds it had
      not caused, on a stretch nobody was measuring.
    - **The halves split at the reference's slowest point, not at `apex_index`.** The
      detected apex is the point of tightest curvature, and it lands on the corner's
      first metre often enough to matter: three of twelve corners at Spa, one of four
      on the generated track. A zero-width entry window silently drops every entry tip.
    - **Exit closes `EXIT_LOOKAHEAD` past the corner**, where a slow exit finishes
      being paid for, rather than at the exit point — which would credit it to the
      following straight.

    Consecutive corners are clipped so they never share a metre. The ranking is a
    comparison between corners, and a second charged to two of them inflates both.

    Splitting at all only became worth doing once `telemetry/reckon.py` reconstructed
    the distance channel: against the game's 5 Hz `mLapDist` the delta moved in 0.2 s
    steps, and both halves of a corner came back as the same multiple of one step.
    """
    windows: list[dict[Phase, tuple[int, int]]] = []
    previous_end = 0
    for corner, metrics in zip(corners, reference, strict=True):
        opening = corner.start if metrics.brake_point is None else metrics.brake_point
        start = max(previous_end, _index(min(opening, corner.start), spacing, length))
        split = max(start, _index(metrics.min_speed_distance, spacing, length))
        end = max(split, _index(corner.end + EXIT_LOOKAHEAD, spacing, length))
        windows.append({Phase.ENTRY: (start, split), Phase.EXIT: (split, end)})
        previous_end = end
    return windows


def root_causes(tips: list[CoachingTip]) -> list[CoachingTip]:
    """One relative tip per corner-half: the earliest link in the chain that fired.

    Braking 40 m early, reaching the apex 20 km/h slow and leaving the corner slow are
    one mistake described three times, and every one of them carries the same seconds
    because they lost the same seconds. Showing all three spends a driver's whole
    attention budget on one corner and double-counts its cost in the ranking; showing
    the last of them ("carry more speed at the apex") is advice that cannot be acted
    on, because the reason the apex was slow happened 40 m earlier.

    So the order in `_PHASE_OF` decides: the action furthest upstream wins, and the
    symptoms it caused are dropped. If the driver braked in the right place with the
    right pressure and was *still* slow at the apex, nothing upstream fired and the
    apex tip is the one that survives.

    Technique tips pass through untouched — they have no phase, and each is already
    the only thing its rule has to say about that corner.
    """
    order = {cause: i for i, cause in enumerate(_PHASE_OF)}
    best: dict[tuple[int, Phase], CoachingTip] = {}
    passthrough: list[CoachingTip] = []

    for tip in tips:
        if tip.kind is TipKind.TECHNIQUE:
            passthrough.append(tip)
            continue
        key = (tip.corner_number, _PHASE_OF[tip.cause])
        incumbent = best.get(key)
        if incumbent is None or order[tip.cause] < order[incumbent.cause]:
            best[key] = tip

    kept = {tip.key for tip in best.values()}
    # Rebuilt in the input's order rather than the dict's, so the ranking `evaluate_lap`
    # established survives this filter.
    return [tip for tip in tips if tip.kind is TipKind.RELATIVE and tip.key in kept] + passthrough


def corner_cost(delta: np.ndarray, windows: dict[Phase, tuple[int, int]]) -> float:
    """Seconds a corner cost: its braking zone, its middle, and its exit.

    Exactly the sum of its two phase costs — the windows are adjacent and `time_lost`
    is a difference of endpoints — so the report's "worst corners" line and the tips
    ranked beneath it can never disagree about what a corner cost. They did once: the
    report measured `[start, end]` and the rules `[start, end + lookahead]`, and a
    single run printed "worst: corner 6 -0.79s" above a tip for corner 6 saying -0.99s.
    """
    return sum(time_lost(delta, *window) for window in windows.values())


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

    windows = phase_windows(corners, reference, len(delta), spacing)
    for corner, cur, ref, window in zip(corners, current, reference, windows, strict=True):
        lost = {phase: time_lost(delta, *window[phase]) for phase in Phase}
        # Only the relative rules are gated on time lost, and `evaluate_corner` applies
        # that gate per half. Technique rules must run on every corner, including the
        # ones that lost nothing — on the reference lap itself the delta is zero
        # everywhere, and that is precisely the lap where unused grip is the only
        # thing left to say.
        if max(lost.values()) >= thresholds.min_time_lost:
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
