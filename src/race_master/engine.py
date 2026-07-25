"""Wiring: frames in, render state out.

This is the only place the four stages meet. It exists so the overlay never touches
analysis code and the analysis code never touches Qt — either one can be replaced
without the other noticing.

Two rates live here, and keeping them apart is the performance story of the whole
app: `push` runs 60 times a second and does almost nothing, while the expensive
corner analysis runs once per lap.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from race_master.analysis.metrics import analyse
from race_master.analysis.reference import BestLapSelector, ReferenceLap
from race_master.coaching.rules import Thresholds, TipTracker, evaluate_lap
from race_master.coaching.tips import MS_TO_KMH, CoachingTip
from race_master.core.delta import delta_curve
from race_master.core.distance import DEFAULT_SPACING
from race_master.core.lap import Lap, LapRecorder
from race_master.telemetry.frame import SessionInfo, TelemetryFrame


@dataclass(frozen=True)
class RenderState:
    """Everything the overlay draws. Plain data — no numpy, no game types.

    Keeping this boundary dumb is what makes the Qt overlay swappable for a web one
    later: it is one `dataclasses.asdict` away from being JSON.
    """

    lap_number: int
    speed_kmh: float
    gear: int
    delta: float | None
    """Seconds against the reference at this point on track. None until a reference exists."""

    last_lap_time: float | None
    best_lap_time: float | None
    tips: list[CoachingTip] = field(default_factory=list)


class CoachEngine:
    def __init__(
        self,
        session: SessionInfo,
        reference: ReferenceLap | None = None,
        spacing: float = DEFAULT_SPACING,
        thresholds: Thresholds | None = None,
        tracker: TipTracker | None = None,
    ) -> None:
        self._recorder = LapRecorder(session.track_length, spacing)
        self._selector = BestLapSelector(reference)
        self._tracker = tracker or TipTracker()
        self._thresholds = thresholds or Thresholds()
        self._spacing = spacing
        self._lap_start: float | None = None
        self._tips: list[CoachingTip] = []
        self._last_lap_time: float | None = None

    @property
    def reference(self) -> ReferenceLap | None:
        return self._selector.reference

    def push(self, frame: TelemetryFrame) -> RenderState:
        if self._lap_start is None:
            self._lap_start = frame.elapsed_time

        completed = self._recorder.push(frame)
        if completed is not None:
            self._on_lap_complete(completed)
            self._lap_start = frame.elapsed_time

        return RenderState(
            lap_number=frame.lap_number,
            speed_kmh=frame.speed * MS_TO_KMH,
            gear=frame.gear,
            delta=self._live_delta(frame),
            last_lap_time=self._last_lap_time,
            best_lap_time=self._selector.reference.lap_time if self._selector.reference else None,
            tips=self._tips,
        )

    def _live_delta(self, frame: TelemetryFrame) -> float | None:
        """How far ahead or behind the reference the car is *right now*.

        Cheap by construction: the reference's time at this track position is a
        single array lookup, because the reference is already on the distance grid.
        """
        reference = self._selector.reference
        if reference is None or self._lap_start is None:
            return None
        index = reference.lap.index_of(frame.lap_distance)
        return (frame.elapsed_time - self._lap_start) - float(reference.lap.time[index])

    def _on_lap_complete(self, lap: Lap) -> None:
        self._last_lap_time = lap.lap_time
        reference = self._selector.reference

        # Compare against the previous best *before* promoting this lap, otherwise a
        # new personal best would be graded against itself and produce no advice.
        if reference is not None:
            tips = evaluate_lap(
                current=analyse(lap, reference.corners),
                reference=reference.metrics,
                corners=reference.corners,
                delta=delta_curve(lap, reference.lap),
                spacing=self._spacing,
                thresholds=self._thresholds,
            )
            self._tips = self._tracker.update(tips)

        self._selector.offer(lap)
