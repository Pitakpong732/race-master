from __future__ import annotations

import numpy as np
import pytest

from race_master.core.lap import (
    MAX_STOPPED_TIME,
    Lap,
    LapRecorder,
    LapRejected,
)
from race_master.telemetry.frame import TelemetryFrame
from race_master.telemetry.synthetic import DEFAULT_TRACK, SyntheticSource

TRACK_LENGTH = sum(s.length for s in DEFAULT_TRACK)


def _frame(lap: int, distance: float, elapsed: float, speed: float = 50.0) -> TelemetryFrame:
    return TelemetryFrame(
        elapsed_time=elapsed,
        lap_number=lap,
        lap_distance=distance,
        speed=speed,
        throttle=1.0,
        brake=0.0,
        steering=0.0,
        gear=5,
        rpm=6000.0,
        lateral_accel=0.0,
        longitudinal_accel=0.0,
    )


def test_laps_land_on_a_shared_grid(fast_laps: list[Lap], slow_laps: list[Lap]):
    # This is the property the entire comparison rests on: same track, same grid,
    # so element i of any two laps refers to the same point on the circuit.
    assert np.array_equal(fast_laps[0].distance, slow_laps[0].distance)
    assert len(fast_laps[0].time) == len(fast_laps[0].distance)


def test_slow_driver_takes_longer(fast_laps: list[Lap], slow_laps: list[Lap]):
    assert slow_laps[0].lap_time > fast_laps[0].lap_time


def test_final_lap_is_never_emitted():
    # A lap only completes when the car crosses the line again, so N laps of frames
    # yield N-1 laps. Emitting the trailing partial lap would poison the reference.
    source = SyntheticSource(laps=3, jitter=0.0)
    recorder = LapRecorder(source.session.track_length)
    completed = [lap for frame in source if (lap := recorder.push(frame)) is not None]
    assert len(completed) == 2


def test_short_lap_is_discarded():
    # An out-lap or a lap where the driver reset to the pits covers a fraction of the
    # track. Letting one through would produce a "reference" with an absurd lap time.
    recorder = LapRecorder(TRACK_LENGTH)
    for i in range(50):
        assert recorder.push(_frame(1, i * 10.0, i * 0.2)) is None
    assert recorder.push(_frame(2, 0.0, 10.2)) is None


def _drive_a_lap(recorder: LapRecorder, stopped_for: float = 0.0, lap: int = 1) -> Lap | None:
    """Push one full lap, standing still half way round for `stopped_for` seconds.

    While stopped the car covers no distance and time keeps running — which is the
    whole point of the fixture, because that is exactly the shape the distance grid
    cannot represent.
    """
    speed, step = 50.0, 10.0
    elapsed, distance = 0.0, 0.0
    stopped = False
    while distance < TRACK_LENGTH:
        recorder.push(_frame(lap, distance, elapsed, speed))
        if stopped_for and not stopped and distance >= TRACK_LENGTH / 2:
            stopped = True
            for _ in range(10):
                elapsed += stopped_for / 10
                recorder.push(_frame(lap, distance, elapsed, speed=0.0))
        distance += step
        elapsed += step / speed
    return recorder.push(_frame(lap + 1, 0.0, elapsed))


def test_a_lap_the_car_stopped_during_is_not_a_lap():
    # A trip through the pit box covers the whole track and crosses the line like any
    # other lap. Spa had a 4:03 one and a 21:42 one, both graded corner by corner.
    recorder = LapRecorder(TRACK_LENGTH)
    assert _drive_a_lap(recorder, stopped_for=3.0) is None
    assert recorder.rejected is LapRejected.STOPPED

    dropped = recorder.rejections[-1]
    # Measured in the time domain, which is the only place it exists: a stationary car
    # advances no distance, so on the grid those three seconds occupy one cell.
    assert dropped.measurement == pytest.approx(3.0)


def test_a_brief_stop_does_not_discard_a_lap():
    # The threshold is not zero on purpose — one torn frame reading zero speed must
    # not cost the driver a lap they actually drove.
    recorder = LapRecorder(TRACK_LENGTH)
    assert _drive_a_lap(recorder, stopped_for=MAX_STOPPED_TIME / 2) is not None
    assert recorder.rejected is None
    assert recorder.rejections == []


def test_generated_laps_are_never_rejected():
    # The load-bearing negative, in the mould of
    # `test_a_lap_against_itself_produces_nothing`: a lap driven properly must survive
    # every gate here. If the stop rule can trip on clean driving, it is measuring
    # something other than stopping.
    source = SyntheticSource(laps=4, jitter=0.0)
    recorder = LapRecorder(source.session.track_length)
    for frame in source:
        recorder.push(frame)
    assert recorder.rejections == []


def test_a_short_lap_says_it_was_short_not_that_it_stopped():
    # Both drops read as "no lap" to the caller, and the driver is told which — so
    # they must not be able to swap.
    recorder = LapRecorder(TRACK_LENGTH)
    for i in range(50):
        recorder.push(_frame(1, i * 10.0, i * 0.2))
    recorder.push(_frame(2, 0.0, 10.2))
    assert recorder.rejected is LapRejected.COVERAGE
    assert recorder.rejections[-1].measurement == pytest.approx(490.0)


def test_lap_boundary_detected_without_lap_number_change():
    # Some sources bump lap_number a beat after the line; the distance wrap is the
    # fallback that keeps laps aligned when that happens.
    recorder = LapRecorder(TRACK_LENGTH)
    steps = int(TRACK_LENGTH / 10)
    for i in range(steps):
        recorder.push(_frame(1, i * 10.0, i * 0.2))
    completed = recorder.push(_frame(1, 5.0, steps * 0.2))
    assert completed is not None
