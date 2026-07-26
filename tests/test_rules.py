from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from race_master.analysis.metrics import analyse
from race_master.analysis.reference import ReferenceLap
from race_master.coaching.rules import (
    Phase,
    Thresholds,
    TipTracker,
    corner_cost,
    evaluate_lap,
    evaluate_technique,
    phase_of,
    phase_windows,
    root_causes,
)
from race_master.coaching.tips import Cause, CoachingTip, TipKind
from race_master.core.delta import delta_curve, time_lost
from race_master.core.lap import Lap


def _tips(reference: ReferenceLap, lap: Lap) -> list[CoachingTip]:
    return evaluate_lap(
        current=analyse(lap, reference.corners, reference.envelope),
        reference=reference.metrics,
        corners=reference.corners,
        delta=delta_curve(lap, reference.lap),
    )


def _relative(tips: list[CoachingTip]) -> list[CoachingTip]:
    return [t for t in tips if t.kind is TipKind.RELATIVE]


def test_a_lap_against_itself_produces_no_relative_tips(reference: ReferenceLap):
    # The most important negative case. If the reference lap can criticise itself for
    # being *inconsistent*, every threshold is too tight and the overlay will be noise.
    assert _relative(_tips(reference, reference.lap)) == []


def test_a_lap_against_itself_can_still_be_coached_on_technique(reference: ReferenceLap):
    # The counterpart, and the reason this whole split exists: comparing a lap with
    # itself cancels out every relative rule, but the car's limits do not cancel. If
    # this ever returns nothing, absolute coaching has silently stopped working and
    # the system is back to only measuring consistency.
    tips = _tips(reference, reference.lap)
    assert any(t.kind is TipKind.TECHNIQUE for t in tips)


def test_a_flat_out_corner_is_never_told_to_use_more_grip(reference: ReferenceLap):
    # Found on the first real session: at Spa the driver was flat through Blanchimont,
    # whose grip-limited speed is higher than the car's top speed. Grip usage read 44%,
    # and without the flat-out gate the coach would have spent every lap asking for
    # speed that no amount of commitment can produce.
    corner = reference.corners[0]
    metrics = replace(
        reference.metrics[0],
        grip_used=0.44,
        mean_throttle=1.0,
        peak_brake=0.0,
    )

    assert evaluate_technique(corner, metrics, Thresholds()) == []
    # ...and the same corner off the throttle is still coached, so the gate is the
    # throttle and not something incidental to the fixture.
    lifted = replace(metrics, mean_throttle=0.4)
    assert any(
        t.cause is Cause.GRIP_UNUSED for t in evaluate_technique(corner, lifted, Thresholds())
    )


def test_technique_tips_never_claim_a_time_cost(reference: ReferenceLap, slow_laps: list[Lap]):
    # Converting unused grip into seconds needs a minimum-lap-time solve this project
    # does not have. A number here would look authoritative and be invented.
    for tip in _tips(reference, slow_laps[0]):
        if tip.kind is TipKind.TECHNIQUE:
            assert tip.time_lost is None


def test_injected_mistakes_are_all_diagnosed(reference: ReferenceLap, slow_laps: list[Lap]):
    causes = {tip.cause for tip in _tips(reference, slow_laps[0])}
    assert Cause.BRAKE_EARLY in causes
    assert Cause.APEX_SLOW in causes
    assert Cause.COASTING in causes


def test_tips_are_ranked_by_time_cost(reference: ReferenceLap, slow_laps: list[Lap]):
    # Ranking by seconds rather than by how wrong something looks is what stops the
    # overlay shouting about a dramatic error in a corner that costs nothing.
    tips = _relative(_tips(reference, slow_laps[0]))
    assert tips == sorted(tips, key=lambda t: t.time_lost or 0.0, reverse=True)


def _windows(reference: ReferenceLap, delta: np.ndarray, spacing: float = 1.0):
    windows = phase_windows(reference.corners, reference.metrics, len(delta), spacing)
    return {c.number: w for c, w in zip(reference.corners, windows, strict=True)}


def test_a_tip_is_charged_only_the_half_of_the_corner_it_describes(
    reference: ReferenceLap, slow_laps: list[Lap]
):
    # Every rule in a corner used to be handed the corner's total, so five tips each
    # claimed the same 1.79s and the ranking degenerated into rule declaration order.
    # A tip is now worth what its own half of the corner cost — which is also what
    # lets a slow apex in a corner the driver *gained* time entering score nothing.
    lap = slow_laps[0]
    delta = delta_curve(lap, reference.lap)
    windows = _windows(reference, delta)

    for tip in _relative(_tips(reference, lap)):
        window = windows[tip.corner_number][phase_of(tip.cause)]
        assert tip.time_lost == pytest.approx(time_lost(delta, *window))


def test_the_halves_of_a_corner_add_up_to_the_corner(reference: ReferenceLap, slow_laps: list[Lap]):
    # The report prints "worst: corner 6 -0.79s" from corner_cost and ranks tips
    # beneath it by phase cost. They contradicted each other once, when the two were
    # measured over different windows; adjacent halves summing to the whole is what
    # makes that impossible rather than merely unlikely.
    delta = delta_curve(slow_laps[0], reference.lap)
    windows = _windows(reference, delta)

    for corner in reference.corners:
        window = windows[corner.number]
        halves = sum(time_lost(delta, *window[phase]) for phase in Phase)
        assert corner_cost(delta, window) == pytest.approx(halves)


def test_corner_windows_never_charge_a_metre_to_two_corners(reference: ReferenceLap):
    # Entry now opens at the braking point, which sits before turn-in and can reach
    # back into the previous corner's exit. Overlapping there would bill one second of
    # loss to two corners and inflate both sides of a ranking that compares them.
    windows = phase_windows(reference.corners, reference.metrics, len(reference.lap.distance))

    for earlier, later in zip(windows, windows[1:], strict=False):
        assert earlier[Phase.EXIT][1] <= later[Phase.ENTRY][0]
    for window in windows:
        assert window[Phase.ENTRY][1] == window[Phase.EXIT][0]


def test_only_the_root_cause_of_each_half_survives(reference: ReferenceLap, slow_laps: list[Lap]):
    # Braking 40 m early, apexing slow and exiting slow are one mistake described three
    # times, and each carried the same seconds. Showing all three spends the driver's
    # whole attention on one corner and counts its cost three times over.
    roots = _relative(root_causes(_tips(reference, slow_laps[0])))

    halves = [(tip.corner_number, phase_of(tip.cause)) for tip in roots]
    assert len(halves) == len(set(halves))
    assert roots, "the generated slow lap must still produce coaching"


def test_the_surviving_cause_is_the_one_upstream(reference: ReferenceLap):
    # Precedence runs with the driver's actions: where you braked, then how hard, then
    # the speed that came out of it. Telling someone to carry more apex speed when the
    # reason they cannot is 40 m of early braking is advice they cannot act on.
    corner, cost = 3, 0.5
    tips = [
        CoachingTip(corner, Cause.APEX_SLOW, 12.0, cost),
        CoachingTip(corner, Cause.BRAKE_EARLY, 40.0, cost),
        CoachingTip(corner, Cause.UNDER_BRAKING, 80.0, cost),
    ]
    assert [t.cause for t in root_causes(tips)] == [Cause.BRAKE_EARLY]


def test_root_causes_keeps_the_two_halves_apart(reference: ReferenceLap):
    # One tip per half, not one per corner: a corner can be fluffed on the way in and
    # again on the way out, and those are two separate things to fix.
    entry = CoachingTip(3, Cause.BRAKE_EARLY, 40.0, 0.4)
    exit_ = CoachingTip(3, Cause.THROTTLE_LATE, 30.0, 0.2)
    assert root_causes([entry, exit_]) == [entry, exit_]


def test_technique_tips_pass_through_root_causes(reference: ReferenceLap, slow_laps: list[Lap]):
    # They have no phase and no seconds, and each rule already says one thing per
    # corner. Running them through the phase filter would raise on the lookup.
    tips = _tips(reference, slow_laps[0])
    before = [t for t in tips if t.kind is TipKind.TECHNIQUE]
    after = [t for t in root_causes(tips) if t.kind is TipKind.TECHNIQUE]
    assert before == after


def test_relative_tips_come_before_technique_tips(reference: ReferenceLap, slow_laps: list[Lap]):
    # "You were slower than usual here" is the more urgent reading, and the two are
    # not comparable anyway — one is ranked in seconds, the other has no seconds.
    kinds = [t.kind for t in _tips(reference, slow_laps[0])]
    assert kinds == sorted(kinds, key=lambda k: k is TipKind.TECHNIQUE)


def test_corners_that_cost_nothing_are_skipped(reference: ReferenceLap, slow_laps: list[Lap]):
    strict = Thresholds(min_time_lost=1e9)
    tips = evaluate_lap(
        current=analyse(slow_laps[0], reference.corners, reference.envelope),
        reference=reference.metrics,
        corners=reference.corners,
        delta=delta_curve(slow_laps[0], reference.lap),
        thresholds=strict,
    )
    # Only the relative rules answer to time lost. Technique rules must survive this,
    # because on a lap that lost nothing they are the only thing left to say.
    assert _relative(tips) == []


def test_messages_name_the_corner_and_the_number(reference: ReferenceLap, slow_laps: list[Lap]):
    for tip in _tips(reference, slow_laps[0]):
        assert f"โค้ง {tip.corner_number}" in tip.message
        assert "{" not in tip.message


class TestTipTracker:
    def _tip(self, corner: int, cause: Cause) -> CoachingTip:
        return CoachingTip(corner_number=corner, cause=cause, magnitude=10.0, time_lost=0.2)

    def test_a_one_off_mistake_is_not_coached(self):
        # A single lock-up is not a technique problem, and telling the driver it is
        # trains them to ignore the overlay.
        tracker = TipTracker(min_laps=2)
        assert tracker.update([self._tip(1, Cause.BRAKE_EARLY)]) == []

    def test_a_repeated_mistake_surfaces(self):
        tracker = TipTracker(min_laps=2)
        tip = self._tip(1, Cause.BRAKE_EARLY)
        tracker.update([tip])
        assert tracker.update([tip]) == [tip]

    def test_streak_resets_when_the_mistake_stops(self):
        tracker = TipTracker(min_laps=2)
        tip = self._tip(1, Cause.BRAKE_EARLY)
        tracker.update([tip])
        tracker.update([])
        assert tracker.update([tip]) == []

    def test_output_is_capped(self):
        tracker = TipTracker(min_laps=1, limit=3)
        tips = [self._tip(i, Cause.APEX_SLOW) for i in range(1, 8)]
        assert len(tracker.update(tips)) == 3

    def test_a_flood_of_relative_tips_cannot_bury_the_technique_one(self):
        # A single bad corner can produce five relative tips. Under one shared cap they
        # would push technique advice off the overlay for the whole session — and on a
        # clean lap technique advice is the only advice there is.
        tracker = TipTracker(min_laps=1, limit=2, technique_limit=1)
        flood = [self._tip(i, Cause.APEX_SLOW) for i in range(1, 8)]
        technique = CoachingTip(corner_number=3, cause=Cause.GRIP_UNUSED, magnitude=70.0)

        shown = tracker.update([*flood, technique])
        assert technique in shown
        assert sum(t.kind is TipKind.RELATIVE for t in shown) == 2
