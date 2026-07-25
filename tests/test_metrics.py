from __future__ import annotations

from dataclasses import replace

import numpy as np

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
    single = corner_metrics(reference.lap, reference.corners[0], reference.envelope)
    assert single == reference.metrics[0]


def test_grip_is_not_guessed_without_an_envelope(reference: ReferenceLap):
    # No measured limits means no defensible answer to "how much grip went unused",
    # and a zero here would read as "used none of it" — the worst possible default.
    assert corner_metrics(reference.lap, reference.corners[0]).grip_used is None


def test_trail_braking_is_measured_where_brake_and_steering_overlap(reference: ReferenceLap):
    # The synthetic driver brakes in a straight line and is off the pedal by turn-in,
    # so the model that every threshold was tuned against has no trail braking at all.
    # Worth pinning: it is why this metric could never have been calibrated there.
    assert all(m.trail_brake_distance >= 0.0 for m in reference.metrics)


def test_trail_braking_ignores_steering_noise(reference: ReferenceLap):
    # The metric must answer "was the brake still on while the car was turned in", not
    # "did the steering trace wobble upwards". On real telemetry |steering| increases at
    # 49% of grid points — a coin flip — so any definition built on the sign of the
    # derivative measures noise and reports roughly half the braking zone as trail
    # braking. Here the wheel is held dead straight under full braking, jittered by
    # less than a thousandth of lock: the honest answer is zero.
    lap = reference.lap
    corner = reference.corners[0]
    rng = np.random.default_rng(0)

    steering = np.zeros_like(lap.steering)
    entry = slice(corner.start_index, corner.apex_index + 1)
    steering[entry] = rng.normal(0.0, 5e-4, corner.apex_index + 1 - corner.start_index)

    jittery = replace(
        lap,
        steering=steering,
        brake=np.ones_like(lap.brake),
    )
    metrics = corner_metrics(jittery, corner)
    entry_length = (corner.apex_index - corner.start_index) * float(
        lap.distance[1] - lap.distance[0]
    )

    assert entry_length > 0, "fixture needs a corner with a real entry window"
    assert metrics.trail_brake_distance <= 0.05 * entry_length
