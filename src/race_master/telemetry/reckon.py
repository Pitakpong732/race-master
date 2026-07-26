"""Filling in lap distance between the game's updates.

LMU publishes the two buffers at very different rates. The telemetry buffer — speed,
pedals, accelerations — advances every physics tick, 50 times a second. `mLapDist`
lives in the *scoring* buffer, which the game refreshes **5 times a second**. So nine
frames out of ten arrive carrying the same lap distance as the one before them.

That is not a rounding detail, because this project puts everything in the distance
domain. Measured on a real Spa session:

- 90% of frames land on a duplicate distance, and `resample` discards them — the
  distance grid was being fed 5 Hz of the 50 Hz that was recorded;
- the delta curve becomes a staircase whose steps are the scoring interval, 0.2 s.
  Per-corner costs came out as multiples of ~0.19 s, so ranking tips "by seconds
  lost" was ranking a quantisation artefact;
- brake and throttle points snap to ~10 m at racing speed, which is the same size as
  `Thresholds.brake_point_m`. A tip reading "you braked 17 m early" could be one step
  of the staircase.

The missing distance is recoverable, because the car's speed *is* published at 50 Hz:
between scoring updates the distance advances by the integral of speed. Each update
resets the accumulator, so the reconstruction never drifts for more than one interval
and is exact at every point the game actually told us something.

Deliberately causal — it only ever looks at frames already seen. Interpolating
*between* two scoring updates would be more accurate, but it needs the next update,
which live coaching does not have yet. One algorithm for live and replay is worth
more than a slightly better offline number: the two paths disagreeing about the same
lap is a bug this codebase has already had twice.

**This is a decorator, not something the sources do to themselves**, so recordings on
disk keep the game's raw `mLapDist`. Today's reconstruction is arithmetic on speed; a
better one may come along, and it can only be applied retroactively to sessions that
were stored as the game reported them. Recordings are fixtures — they hold what the
game said, not what we made of it.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

from race_master.telemetry.frame import SessionInfo, TelemetryFrame
from race_master.telemetry.source import TelemetrySource

MAX_FRAME_GAP = 0.5
"""Seconds between frames beyond which no distance is added.

A gap this large is a paused game, a session being loaded, or a stall in the reader —
never a physics tick. Integrating speed across one would invent hundreds of metres of
track the car never covered, and place the car in a corner it has not reached.
"""

MAX_CARRY = 100.0
"""Metres the reconstruction may add before it stops.

Insurance against a scoring buffer that stops updating while frames keep arriving.
Standing still at the limit is wrong, but it is wrong *and bounded* — an unbounded
integrator would sweep the car through the rest of the lap.
"""


class DistanceReckoner:
    """Advances lap distance by the speed integral while scoring repeats itself.

    Idempotent by construction: fed a stream whose distance already changes every
    frame, it never accumulates anything and returns the input untouched. That is what
    makes it safe to apply to a recording without knowing whether the frames in it
    were reconstructed already.
    """

    def __init__(self, max_carry: float = MAX_CARRY, max_gap: float = MAX_FRAME_GAP) -> None:
        self._max_carry = max_carry
        self._max_gap = max_gap
        self._previous: tuple[float, float] | None = None
        """(elapsed_time, lap_distance) of the last frame seen."""

        self._carry = 0.0

    def reckon(self, elapsed_time: float, lap_distance: float, speed: float) -> float:
        """The lap distance this frame should carry, in metres."""
        previous = self._previous
        self._previous = (elapsed_time, lap_distance)

        if previous is None or lap_distance != previous[1]:
            # The game just told us where the car is. Its word replaces ours, which is
            # what stops the reconstruction drifting beyond a single scoring interval.
            self._carry = 0.0
            return lap_distance

        gap = elapsed_time - previous[0]
        if 0.0 < gap <= self._max_gap:
            self._carry = min(self._carry + speed * gap, self._max_carry)
        return lap_distance + self._carry


class ReckonedDistance:
    """Decorates a source, filling in lap distance between the game's updates.

    A decorator so it composes with `RecordingSource` in either order and the choice
    is meaningful: wrapping the recorder (rather than being wrapped by it) is what
    keeps raw `mLapDist` in the file while the coach sees the reconstruction.
    """

    def __init__(self, source: TelemetrySource) -> None:
        self._source = source
        self._reckoner = DistanceReckoner()

    @property
    def session(self) -> SessionInfo:
        return self._source.session

    def __iter__(self) -> Iterator[TelemetryFrame]:
        for frame in self._source:
            distance = self._reckoner.reckon(frame.elapsed_time, frame.lap_distance, frame.speed)
            yield frame if distance == frame.lap_distance else replace(frame, lap_distance=distance)

    def stop(self) -> None:
        self._source.stop()

    def close(self) -> None:
        self._source.close()
