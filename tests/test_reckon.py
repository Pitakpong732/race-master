"""Reconstructing the 90% of lap distance the game does not publish.

The ground truth here is generated, and that is the point: `SyntheticSource` emits a
true distance on every frame, so decimating it to the game's 5 Hz gives a stream whose
correct answer is known exactly — which no recording can offer.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import numpy as np

from race_master.telemetry.frame import SessionInfo, TelemetryFrame
from race_master.telemetry.reckon import MAX_CARRY, DistanceReckoner, ReckonedDistance
from race_master.telemetry.synthetic import SyntheticSource

SCORING_HZ = 5.0
"""What LMU's scoring buffer actually manages, measured on the rig: `mLapDist` changed
once every 0.2 s while the telemetry buffer advanced every 0.02 s."""


class _Frames:
    """A source over a fixed list of frames. Enough to satisfy the protocol."""

    def __init__(self, session: SessionInfo, frames: list[TelemetryFrame]) -> None:
        self._session = session
        self._frames = frames

    @property
    def session(self) -> SessionInfo:
        return self._session

    def __iter__(self) -> Iterator[TelemetryFrame]:
        return iter(self._frames)

    def stop(self) -> None:
        return None

    def close(self) -> None:
        return None


def _decimated(frames: list[TelemetryFrame], hz: float = SCORING_HZ) -> list[TelemetryFrame]:
    """The same frames with lap distance held at `hz`, as the game publishes it."""
    held = frames[0].lap_distance
    last_update = frames[0].elapsed_time
    out = []
    for frame in frames:
        if frame.elapsed_time - last_update >= 1.0 / hz:
            held = frame.lap_distance
            last_update = frame.elapsed_time
        out.append(replace(frame, lap_distance=held))
    return out


def _lap_of_frames() -> tuple[SessionInfo, list[TelemetryFrame]]:
    source = SyntheticSource(laps=2, jitter=0.0)
    return source.session, list(source)


def test_reconstruction_recovers_the_distance_the_game_stopped_publishing():
    session, truth = _lap_of_frames()
    coarse = _Frames(session, _decimated(truth))

    reckoned = list(ReckonedDistance(coarse))

    error = np.array(
        [r.lap_distance - t.lap_distance for r, t in zip(reckoned, truth, strict=True)]
    )
    held = np.array(
        [c.lap_distance - t.lap_distance for c, t in zip(_decimated(truth), truth, strict=True)]
    )
    # The reconstruction is not exact — it integrates speed forward and the game's next
    # word overrides it — but it must be far better than holding the last value, which
    # is what every consumer saw before.
    assert np.abs(error).max() < np.abs(held).max() / 5
    assert np.abs(error).max() < 1.0


def test_a_channel_that_already_moves_every_frame_is_left_alone():
    # Idempotence, and it is load-bearing: this decorator is applied on replay without
    # knowing whether the recording was made before or after the fix. Reconstructing a
    # reconstruction would double every gap.
    session, truth = _lap_of_frames()

    once = list(ReckonedDistance(_Frames(session, truth)))
    twice = list(ReckonedDistance(_Frames(session, once)))

    assert [f.lap_distance for f in once] == [f.lap_distance for f in truth]
    assert [f.lap_distance for f in twice] == [f.lap_distance for f in truth]


def test_no_distance_is_invented_across_a_break_in_the_stream():
    # A paused game, a session loading, a stalled reader. Integrating 80 m/s across a
    # two-second hole would place the car 160 m down the track, in a corner it has not
    # reached — worse than the staircase this module exists to remove.
    reckoner = DistanceReckoner()
    assert reckoner.reckon(elapsed_time=10.0, lap_distance=500.0, speed=80.0) == 500.0
    assert reckoner.reckon(elapsed_time=12.0, lap_distance=500.0, speed=80.0) == 500.0


def test_the_reconstruction_stops_rather_than_running_away():
    # If scoring stops updating while frames keep arriving, a bounded error beats an
    # integrator sweeping the car through the rest of the lap.
    reckoner = DistanceReckoner()
    distance = 0.0
    for i in range(600):
        distance = reckoner.reckon(elapsed_time=i * 0.02, lap_distance=1000.0, speed=80.0)
    assert distance == 1000.0 + MAX_CARRY
