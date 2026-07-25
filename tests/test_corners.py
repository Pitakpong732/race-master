from __future__ import annotations

import numpy as np

from race_master.analysis.corners import curvature, detect_corners
from race_master.core.lap import Lap
from race_master.telemetry.synthetic import DEFAULT_TRACK

TRACK_CORNERS = [s for s in DEFAULT_TRACK if s.radius is not None]


def test_finds_every_corner_on_the_track(fast_laps: list[Lap]):
    corners = detect_corners(fast_laps[0])
    assert len(corners) == len(TRACK_CORNERS)
    assert [c.number for c in corners] == [1, 2, 3, 4]


def test_turn_direction_matches_the_track(fast_laps: list[Lap]):
    corners = detect_corners(fast_laps[0])
    assert [c.direction for c in corners] == [s.direction for s in TRACK_CORNERS]


def test_apex_is_the_slowest_point_inside_the_corner(fast_laps: list[Lap]):
    lap = fast_laps[0]
    for corner in detect_corners(lap):
        assert corner.start_index <= corner.apex_index <= corner.end_index
        body = lap.speed[corner.start_index : corner.end_index + 1]
        assert lap.speed[corner.apex_index] == body.min()


def test_radius_estimate_is_in_the_right_ballpark(fast_laps: list[Lap]):
    # Smoothing shaves the curvature peak, so this checks the estimate is sane
    # rather than exact — a segmentation that reported 300m for a 28m hairpin would
    # put the braking analysis window in the wrong place entirely.
    corners = detect_corners(fast_laps[0])
    for corner, segment in zip(corners, TRACK_CORNERS, strict=True):
        assert segment.radius is not None
        assert 0.5 * segment.radius < corner.min_radius < 2.0 * segment.radius


def test_curvature_ignores_a_stationary_car(fast_laps: list[Lap]):
    # v^2 in the denominator explodes near zero speed and would invent a corner in
    # the pit box, so speed is floored before the division.
    lap = fast_laps[0]
    parked = Lap(
        lap_number=lap.lap_number,
        distance=lap.distance,
        time=lap.time,
        speed=np.zeros_like(lap.speed),
        throttle=lap.throttle,
        brake=lap.brake,
        steering=lap.steering,
        lateral_accel=lap.lateral_accel,
    )
    assert np.all(np.isfinite(curvature(parked)))


def test_a_straight_produces_no_corners(fast_laps: list[Lap]):
    lap = fast_laps[0]
    flat = Lap(
        lap_number=lap.lap_number,
        distance=lap.distance,
        time=lap.time,
        speed=lap.speed,
        throttle=lap.throttle,
        brake=lap.brake,
        steering=np.zeros_like(lap.steering),
        lateral_accel=np.zeros_like(lap.lateral_accel),
    )
    assert detect_corners(flat) == []
