from __future__ import annotations

from race_master.analysis.metrics import analyse, corner_metrics
from race_master.analysis.reference import ReferenceLap
from race_master.core.lap import Lap


def test_braking_happens_before_the_apex(reference: ReferenceLap):
    for corner, metrics in zip(reference.corners, reference.metrics, strict=True):
        if metrics.brake_point is not None:
            assert metrics.brake_point < corner.apex
            assert metrics.peak_brake > 0


def test_throttle_comes_back_after_the_apex(reference: ReferenceLap):
    for metrics in reference.metrics:
        if metrics.throttle_on_distance is not None:
            assert metrics.throttle_on_distance >= metrics.min_speed_distance


def test_minimum_speed_is_below_entry_speed(reference: ReferenceLap):
    for metrics in reference.metrics:
        assert metrics.min_speed <= metrics.entry_speed


def test_weaker_braking_moves_the_brake_point_earlier(
    reference: ReferenceLap, slow_laps: list[Lap]
):
    # The whole point of measuring brake points: a driver who cannot commit to the
    # pedal has to start braking sooner, and that is visible and correctable.
    slow = analyse(slow_laps[0], reference.corners)
    earlier = [
        s.brake_point < r.brake_point
        for s, r in zip(slow, reference.metrics, strict=True)
        if s.brake_point is not None and r.brake_point is not None
    ]
    assert earlier and all(earlier)


def test_slow_driver_carries_less_apex_speed(reference: ReferenceLap, slow_laps: list[Lap]):
    slow = analyse(slow_laps[0], reference.corners)
    assert all(s.min_speed < r.min_speed for s, r in zip(slow, reference.metrics, strict=True))


def test_coasting_is_detected(reference: ReferenceLap, slow_laps: list[Lap]):
    # The slow driver model spends 30m after each apex on neither pedal.
    slow = analyse(slow_laps[0], reference.corners)
    assert sum(s.coast_time for s in slow) > sum(r.coast_time for r in reference.metrics)


def test_metrics_are_computed_per_corner(reference: ReferenceLap):
    single = corner_metrics(reference.lap, reference.corners[0])
    assert single == reference.metrics[0]
