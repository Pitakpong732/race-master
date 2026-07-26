"""Wiring: frames in, render state out.

This is the only place the four stages meet. It exists so the overlay never touches
analysis code and the analysis code never touches Qt — either one can be replaced
without the other noticing.

Two rates live here, and keeping them apart is the performance story of the whole
app: `push` runs 60 times a second and does almost nothing, while the expensive
corner analysis runs once per lap.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from race_master.analysis.grip import EnvelopeBuilder, GripEnvelope
from race_master.analysis.metrics import analyse
from race_master.analysis.reference import BestLapSelector, ReferenceLap
from race_master.coaching.rules import Thresholds, TipTracker, evaluate_lap, root_causes
from race_master.coaching.tips import (
    LAP_NOT_COUNTED,
    LAP_STOPPED_NOT_COUNTED,
    MS_TO_KMH,
    WAITING_FOR_REFERENCE,
    WAITING_FOR_REPEAT,
    CoachingTip,
)
from race_master.core.delta import delta_curve
from race_master.core.distance import DEFAULT_SPACING
from race_master.core.lap import Lap, LapRecorder, LapRejected
from race_master.telemetry.frame import SessionInfo, TelemetryFrame

_DROP_MESSAGE = {
    LapRejected.COVERAGE: LAP_NOT_COUNTED,
    LapRejected.STOPPED: LAP_STOPPED_NOT_COUNTED,
}
"""Why the last lap did not count, in the driver's language.

The mapping sits here rather than in `core/` (which holds no messages) or in
`coaching/tips.py` (which would then have to import the recorder to spell one dict).
"""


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
    """The last lap that *counted*, which is not always the last lap driven. A dropped
    lap leaves this untouched, so anything pairing it with a lap number has to check
    `lap_counted` first or it will report a pit stop as a 2:26."""

    best_lap_time: float | None
    tips: list[CoachingTip] = field(default_factory=list)
    lap_counted: bool = True
    """Whether the most recent crossing produced a usable lap. Holds its answer until
    the next crossing, the same way `status` does."""

    status: str | None = None
    """Why there are no tips, in Thai. None whenever `tips` is non-empty.

    Built here rather than in the overlay so the paint path stays free of logic, and
    so a future web overlay gets the same explanation for free."""


class CoachEngine:
    def __init__(
        self,
        session: SessionInfo,
        reference: ReferenceLap | None = None,
        spacing: float = DEFAULT_SPACING,
        thresholds: Thresholds | None = None,
        tracker: TipTracker | None = None,
        on_reference: Callable[[ReferenceLap], None] | None = None,
    ) -> None:
        self._recorder = LapRecorder(session.track_length, spacing)
        self._selector = BestLapSelector(reference)
        self._on_reference = on_reference
        self._envelope = EnvelopeBuilder()
        self._tracker = tracker or TipTracker()
        self._thresholds = thresholds or Thresholds()
        self._spacing = spacing
        self._lap_start: float | None = None
        self._tips: list[CoachingTip] = []
        self._last_lap_time: float | None = None
        self._drop_reason: LapRejected | None = None

    @property
    def reference(self) -> ReferenceLap | None:
        return self._selector.reference

    @property
    def envelope(self) -> GripEnvelope | None:
        """The car's measured limits so far this session. None until a lap completes."""
        return self._envelope.envelope

    def push(self, frame: TelemetryFrame) -> RenderState:
        if self._lap_start is None:
            self._lap_start = frame.elapsed_time

        completed = self._recorder.push(frame)
        if self._recorder.crossed_line:
            # Reset the lap clock on the *crossing*, not on a usable lap. Out-laps and
            # reset-to-pit laps are discarded for coverage but still end here, and a
            # clock left running across one makes every delta on the next lap read as
            # a full lap of loss — on precisely the first flying lap the driver watches.
            self._lap_start = frame.elapsed_time
            self._drop_reason = self._recorder.rejected
            if completed is not None:
                self._on_lap_complete(completed)

        return RenderState(
            lap_number=frame.lap_number,
            speed_kmh=frame.speed * MS_TO_KMH,
            gear=frame.gear,
            delta=self._live_delta(frame),
            last_lap_time=self._last_lap_time,
            best_lap_time=self._selector.reference.lap_time if self._selector.reference else None,
            tips=self._tips,
            lap_counted=self._drop_reason is None,
            status=self._status(),
        )

    def _status(self) -> str | None:
        """What the coach is waiting for, or None when it has something to say."""
        if self._tips:
            return None
        if self._drop_reason is not None:
            return _DROP_MESSAGE[self._drop_reason]
        if self._selector.reference is None:
            return WAITING_FOR_REFERENCE
        return WAITING_FOR_REPEAT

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

        # Widen the envelope with this lap before judging it. The car's limits are a
        # property of the session, not of whichever lap happens to be the reference,
        # and measuring them from one lap is what made `live` and `analyse` disagree
        # about the same lap.
        self._envelope.add(lap)
        envelope = self._envelope.envelope

        # Compare against the previous best *before* promoting this lap, otherwise a
        # new personal best would be graded against itself and produce no advice.
        if reference is not None:
            tips = evaluate_lap(
                # `reference.metrics` were measured against an older, narrower envelope.
                # Harmless today because no TECHNIQUE rule reads the reference side —
                # but a rule that compared `grip_used` across two laps would be
                # comparing them on different scales.
                current=analyse(lap, reference.corners, envelope),
                reference=reference.metrics,
                corners=reference.corners,
                delta=delta_curve(lap, reference.lap),
                spacing=self._spacing,
                thresholds=self._thresholds,
            )
            # `root_causes` first: the tracker counts how often a tip repeats, and a
            # symptom that only appears on laps where its cause also fired would build
            # streaks of its own and eventually be shown alongside it.
            self._tips = self._tracker.update(root_causes(tips))

        if self._selector.offer(lap, envelope) and self._on_reference is not None:
            # Told on the lap that sets it, not when the session ends. A driven lap
            # cannot be driven again, and the process does not always get to exit
            # cleanly — closing the overlay's window kills it, which is how a 2:25.6
            # at Spa was lost on 2026-07-26. This is the same bargain as
            # `CHECKPOINT_FRAMES`: a write on the frame that crosses the line costs a
            # few frames of the following straight, and buys the lap back.
            reference = self._selector.reference
            assert reference is not None  # offer() returning True is what sets it
            self._on_reference(reference)
