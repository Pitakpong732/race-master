"""Tests for the live shared-memory source that need neither Windows nor a game.

The struct layout and the player-selection / frame-fusion logic are pure — they
operate on ctypes structures and dataclasses, not on a live mapping — so they run on
the same off-rig machines as the rest of the suite. What they *cannot* verify is that
these offsets match a real build of LMU; that is `race-master probe`'s job, on the
sim rig. These tests guard against the layout drifting from what was transcribed.
"""

from __future__ import annotations

import ctypes

from race_master.telemetry import rf2_structs as rf2
from race_master.telemetry.shared_memory import TelemetrySnapshot, _frame_from, _select_player


def _snapshot(**overrides: float | int | str) -> TelemetrySnapshot:
    fields: dict[str, float | int | str] = dict(
        id=0,
        elapsed_time=12.5,
        lap_number=3,
        lap_start_et=10.0,
        vehicle_name="Oreca 07",
        track_name="Spa",
        speed=70.0,
        gear=5,
        rpm=8000.0,
        throttle=1.0,
        brake=0.0,
        steering=0.1,
        local_accel_x=9.0,
        local_accel_z=-4.0,
    )
    fields.update(overrides)
    return TelemetrySnapshot(**fields)  # type: ignore[arg-type]


def test_struct_sizes_match_the_plugin_layout():
    # These are the sizes the rF2 Shared Memory Map Plugin publishes under pack(4)
    # with Win64 `long`. If a field is added, retyped, or reordered, one of these
    # trips before a wrong offset ever reaches the game and poisons the data.
    assert ctypes.sizeof(rf2.BufferHeader) == 16
    assert ctypes.sizeof(rf2.ScoringInfo) == rf2.SCORING_INFO_SIZE == 548
    assert ctypes.sizeof(rf2.VehicleScoring) == rf2.VEHICLE_SCORING_SIZE == 584


def test_buffer_offsets_are_consistent():
    # The telemetry vehicle array follows a 16-byte header (begin/end/hint/count);
    # scoring has no count in its header, so its info block starts at 12, and the
    # vehicle array right after the info struct.
    assert rf2.VEHICLE_ARRAY_OFFSET == 16
    assert rf2.SCORING_INFO_OFFSET == 12
    expected_vehicle_offset = rf2.SCORING_INFO_OFFSET + ctypes.sizeof(rf2.ScoringInfo)
    assert expected_vehicle_offset == rf2.SCORING_VEHICLE_ARRAY_OFFSET


def test_select_player_prefers_the_is_player_flag():
    vehicles = [
        rf2.VehicleScoring(mID=10, mIsPlayer=False, mControl=2),
        rf2.VehicleScoring(mID=20, mIsPlayer=True, mControl=0),
        rf2.VehicleScoring(mID=30, mIsPlayer=False, mControl=1),
    ]
    assert _select_player(vehicles) == 1


def test_select_player_falls_back_to_local_control():
    # mControl == 0 is "local player in control" — used for the beat before mIsPlayer
    # is set. mControl == 1 is local AI and must not be picked.
    vehicles = [
        rf2.VehicleScoring(mID=10, mIsPlayer=False, mControl=1),
        rf2.VehicleScoring(mID=20, mIsPlayer=False, mControl=0),
    ]
    assert _select_player(vehicles) == 1


def test_select_player_returns_none_when_no_local_driver():
    vehicles = [
        rf2.VehicleScoring(mID=10, mIsPlayer=False, mControl=2),
        rf2.VehicleScoring(mID=20, mIsPlayer=False, mControl=3),
    ]
    assert _select_player(vehicles) is None


def test_frame_takes_lap_distance_from_scoring_not_telemetry():
    # lap_distance is the whole reason the scoring buffer is read; it must come from
    # the argument, never from the telemetry snapshot (which has no such field).
    frame = _frame_from(_snapshot(), lap_distance=1234.5)
    assert frame.lap_distance == 1234.5


def test_frame_passes_inputs_through_and_fixes_accel_signs():
    frame = _frame_from(_snapshot(local_accel_x=9.0, local_accel_z=-4.0), lap_distance=0.0)
    # Longitudinal: forward is rF2's local -z, so speeding up (-z accel) is positive.
    assert frame.longitudinal_accel == 4.0
    # Lateral passes through: positive = left, matching the curvature convention the
    # corner detector and synthetic laps were tuned against.
    assert frame.lateral_accel == 9.0
    assert frame.throttle == 1.0
    assert frame.gear == 5
