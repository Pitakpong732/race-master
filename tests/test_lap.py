from __future__ import annotations

import numpy as np

from race_master.core.lap import Lap, LapRecorder
from race_master.telemetry.frame import TelemetryFrame
from race_master.telemetry.synthetic import DEFAULT_TRACK, SyntheticSource

TRACK_LENGTH = sum(s.length for s in DEFAULT_TRACK)


def _frame(lap: int, distance: float, elapsed: float) -> TelemetryFrame:
    return TelemetryFrame(
        elapsed_time=elapsed,
        lap_number=lap,
        lap_distance=distance,
        speed=50.0,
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


def test_lap_boundary_detected_without_lap_number_change():
    # Some sources bump lap_number a beat after the line; the distance wrap is the
    # fallback that keeps laps aligned when that happens.
    recorder = LapRecorder(TRACK_LENGTH)
    steps = int(TRACK_LENGTH / 10)
    for i in range(steps):
        recorder.push(_frame(1, i * 10.0, i * 0.2))
    completed = recorder.push(_frame(1, 5.0, steps * 0.2))
    assert completed is not None
