from __future__ import annotations

from race_master.analysis.metrics import analyse
from race_master.analysis.reference import ReferenceLap
from race_master.coaching.rules import Thresholds, TipTracker, evaluate_lap
from race_master.coaching.tips import Cause, CoachingTip
from race_master.core.delta import delta_curve
from race_master.core.lap import Lap


def _tips(reference: ReferenceLap, lap: Lap) -> list[CoachingTip]:
    return evaluate_lap(
        current=analyse(lap, reference.corners),
        reference=reference.metrics,
        corners=reference.corners,
        delta=delta_curve(lap, reference.lap),
    )


def test_a_lap_against_itself_produces_nothing(reference: ReferenceLap):
    # The most important negative case. If the reference lap can criticise itself,
    # every threshold is too tight and the overlay will be noise.
    assert _tips(reference, reference.lap) == []


def test_injected_mistakes_are_all_diagnosed(reference: ReferenceLap, slow_laps: list[Lap]):
    causes = {tip.cause for tip in _tips(reference, slow_laps[0])}
    assert Cause.BRAKE_EARLY in causes
    assert Cause.APEX_SLOW in causes
    assert Cause.COASTING in causes


def test_tips_are_ranked_by_time_cost(reference: ReferenceLap, slow_laps: list[Lap]):
    # Ranking by seconds rather than by how wrong something looks is what stops the
    # overlay shouting about a dramatic error in a corner that costs nothing.
    tips = _tips(reference, slow_laps[0])
    assert tips == sorted(tips, key=lambda t: t.time_lost, reverse=True)


def test_corners_that_cost_nothing_are_skipped(reference: ReferenceLap, slow_laps: list[Lap]):
    strict = Thresholds(min_time_lost=1e9)
    tips = evaluate_lap(
        current=analyse(slow_laps[0], reference.corners),
        reference=reference.metrics,
        corners=reference.corners,
        delta=delta_curve(slow_laps[0], reference.lap),
        thresholds=strict,
    )
    assert tips == []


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
