"""A readable dump of what the analysis stage sees in a recorded session.

This exists for one job: tuning `coaching.rules.Thresholds` against real laps. Every
threshold in this project was set against `telemetry/synthetic.py` — a point-mass
model with no sensor noise, no gearshifts and no steering correction — so none of
them has ever met a real driver. Tuning them by watching the overlay is guessing,
because the overlay shows only the surviving tips.

So this prints what the pipeline *saw*, not just what it decided:

- the corner segmentation, because a wrong corner count makes every metric below it
  meaningless and is invisible downstream,
- the per-corner metrics the rules actually compare,
- tips **before and after** `TipTracker`. A rule that fires every lap and a rule that
  never fires both show as silence on the overlay; only the raw column separates
  "threshold too loose" from "mistake not repeated".

Like `engine.py`, this sits at the top level because it spans analysis and coaching.
It computes nothing of its own — every number here comes from the same functions the
live path calls.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from race_master.analysis.corners import Corner
from race_master.analysis.grip import at_limit_fraction, envelope_from, grip_usage
from race_master.analysis.metrics import CornerMetrics, analyse
from race_master.analysis.reference import ReferenceLap
from race_master.coaching.rules import (
    Phase,
    Thresholds,
    TipTracker,
    corner_cost,
    evaluate_lap,
    evaluate_technique,
    phase_windows,
    root_causes,
)
from race_master.coaching.tips import MS_TO_KMH, CoachingTip
from race_master.core.delta import delta_curve
from race_master.core.lap import LapRecorder, LapRejected, Rejection
from race_master.telemetry.reckon import ReckonedDistance
from race_master.telemetry.session_file import ReplaySource


def _lap_time(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:06.3f}"


def _optional(value: float | None, width: int = 8) -> str:
    """Metrics are None on a flat-out corner, which is information, not a gap."""
    return f"{value:{width}.0f}" if value is not None else f"{'—':>{width}}"


def _rejection(rejection: Rejection) -> str:
    """One dropped lap, with the measurement that dropped it.

    The number matters more than the verdict: "stopped 0.8s" next to a threshold of
    0.5 is a lap worth arguing about, and "stopped 1135.0s" is not.
    """
    if rejection.reason is LapRejected.STOPPED:
        detail = f"stopped {rejection.measurement:.1f}s"
    else:
        detail = f"covered {rejection.measurement:.0f} m"
    return f"lap {rejection.lap_number} ({detail})"


def _corner_table(corners: list[Corner]) -> list[str]:
    lines = [
        f"corners detected: {len(corners)}",
        "    #    start     apex      end   dir    radius",
    ]
    for corner in corners:
        side = "L" if corner.direction > 0 else "R"
        radius = f"{corner.min_radius:7.0f}" if corner.min_radius != float("inf") else "      ∞"
        lines.append(
            f"  {corner.number:3d} {corner.start:8.0f} {corner.apex:8.0f} "
            f"{corner.end:8.0f}     {side} {radius}"
        )
    return lines


def _metric_table(
    corners: list[Corner],
    current: list[CornerMetrics],
    reference: list[CornerMetrics],
) -> list[str]:
    """Per-corner metrics, each shown against the reference's value for the same corner.

    Paired rather than absolute because every rule in `rules.py` is a comparison; an
    absolute brake point says nothing about whether it will trigger a tip.
    """
    lines = [
        "      #      brake_pt m         apex m       peak_brk        min_spd kmh"
        "        thr_on m         coast s       steer_rate   grip%  trail m",
    ]
    for corner, cur, ref in zip(corners, current, reference, strict=True):
        grip = f"{100 * cur.grip_used:6.0f}" if cur.grip_used is not None else "     —"
        lines.append(
            f"    {corner.number:3d}  "
            f"{_optional(cur.brake_point, 6)}/{_optional(ref.brake_point, 6)}  "
            # Where the apex actually happened. Hitting it earlier than the reference
            # is the classic cause of running wide on exit, and no rule reads it yet —
            # showing it here is what makes that visible while tuning.
            f"{cur.min_speed_distance:6.0f}/{ref.min_speed_distance:6.0f}  "
            f"{cur.peak_brake:6.2f}/{ref.peak_brake:6.2f}  "
            f"{cur.min_speed * MS_TO_KMH:8.1f}/{ref.min_speed * MS_TO_KMH:6.1f}  "
            f"{_optional(cur.throttle_on_distance, 6)}/"
            f"{_optional(ref.throttle_on_distance, 6)}  "
            f"{cur.coast_time:6.2f}/{ref.coast_time:6.2f}  "
            f"{cur.steering_corrections:7.4f}/{ref.steering_corrections:7.4f}  "
            f"{grip}  {cur.trail_brake_distance:7.0f}"
        )
    return lines


def _tip_lines(
    raw: list[CoachingTip], shown: list[CoachingTip], roots: list[CoachingTip] | None = None
) -> list[str]:
    """Every rule that fired, marked with how far it got.

    Three fates, and telling them apart is the whole job of this column while
    thresholds are being tuned:

    - `shown`   — survived everything and reached the driver.
    - `sympt`   — fired, but `root_causes` judged it downstream of another tip in the
                  same half of the same corner. A threshold change cannot make this
                  one appear; fixing what caused it will make it stop firing.
    - `—`       — a root cause that has not yet repeated across enough laps.
    """
    if not raw:
        return ["    tips: none — no corner cost more than min_time_lost"]

    visible = {tip.key for tip in shown}
    surviving = {tip.key for tip in roots} if roots is not None else visible
    lines = [f"    tips: {len(raw)} raw, {len(shown)} shown"]
    for tip in raw:
        if tip.key in visible:
            mark = "shown"
        elif tip.key not in surviving:
            mark = "sympt"
        else:
            mark = "  —  "
        # Technique tips carry no seconds and none is invented for them, so the column
        # is left blank rather than filled with a zero that would read as "costs nothing".
        cost = f"-{tip.time_lost:5.2f}s" if tip.time_lost is not None else "   tech"
        lines.append(f"      {mark}  {cost}  {tip.message}")
    return lines


def report(
    path: Path,
    show_metrics: bool = False,
    thresholds: Thresholds | None = None,
) -> int:
    """Print the analysis of a recorded session. Returns a process exit code."""
    # Same reconstruction the live path applies, for the same reason and by the same
    # code: `analyse` exists to tune thresholds, and tuning them against a distance
    # channel five times coarser than the one the driver is coached on is tuning the
    # wrong numbers.
    source = ReckonedDistance(ReplaySource(path))
    session = source.session
    # The recorder is built here rather than calling `laps_from`, which is otherwise
    # exactly this loop: tuning needs the laps it *threw away* as much as the ones it
    # kept, and a rule that silently deletes a third of a session is not auditable.
    recorder = LapRecorder(session.track_length)
    laps = [lap for frame in source if (lap := recorder.push(frame)) is not None]

    print(f"{session.track_name} / {session.vehicle_name} / {session.track_length:.0f} m")
    discarded = (
        "discarded: " + ", ".join(_rejection(r) for r in recorder.rejections)
        if recorder.rejections
        else None
    )

    if not laps:
        # A lap must cover 90% of the track and be driven without stopping, and the
        # last lap is never emitted, so an empty result is normal for a short or
        # pit-heavy session rather than a sign of a corrupt recording. Which of those
        # it was is in the discarded line — printed here above all, because this is
        # the case where the reason is the entire content of the report.
        print(
            "\nno complete laps in this recording. A lap counts only if it covers 90% of "
            "the track and the car never stopped during it, and the last lap is never "
            "emitted (nothing proves it finished)."
        )
        if discarded is not None:
            print(discarded)
        return 1

    fastest = min(laps, key=lambda lap: lap.lap_time)
    # Measured across every lap, not just the fastest: the envelope is a property of
    # the car, and the hardest the driver ever braked may well have been on a lap they
    # then ruined elsewhere.
    envelope = envelope_from(laps)
    reference = ReferenceLap.from_lap(fastest, envelope)
    print(
        f"{len(laps)} complete lap(s); reference = lap {fastest.lap_number} "
        f"({_lap_time(fastest.lap_time)})"
    )
    if discarded is not None:
        print(discarded)
    if envelope is None:
        print("grip envelope: not measurable from this session — technique tips are off")
    else:
        print(
            f"grip envelope: lateral {envelope.lateral_g:.2f}g  "
            f"braking {envelope.braking_g:.2f}g  "
            f"acceleration {envelope.acceleration_g:.2f}g  "
            f"({envelope.samples} frames)"
        )
    print()
    print("\n".join(_corner_table(reference.corners)))

    if not reference.corners:
        print(
            "\nNo corners were detected, so no coaching is possible. Either lateral_accel "
            "is not reaching the pipeline, or MIN_CURVATURE in analysis/corners.py is too "
            "high for this data."
        )
        return 1

    # A fresh tracker replayed in lap order, so the shown/suppressed split matches what
    # the driver would have seen on the overlay for this session.
    tracker = TipTracker()
    spacing = float(reference.lap.distance[1] - reference.lap.distance[0])

    for lap in laps:
        gap = lap.lap_time - fastest.lap_time
        # Share of the lap spent at the grip limit. The one summary number that needs
        # no other lap to mean something, so it says whether a session was quick
        # because the driver committed or because the reference was slow.
        at_limit = (
            f"  at-limit {100 * at_limit_fraction(grip_usage(lap, envelope)):4.1f}%"
            if envelope is not None
            else ""
        )
        header = f"\nlap {lap.lap_number}  {_lap_time(lap.lap_time)}  ({gap:+.3f}){at_limit}"
        if lap is fastest:
            # The reference still gets technique tips, and printing them is the whole
            # demonstration: relative rules have nothing to say about the fastest lap
            # of the session, which is exactly the lap a driver most wants improved.
            print(f"{header}   ← reference")
            technique: list[CoachingTip] = []
            for corner, cur in zip(reference.corners, reference.metrics, strict=True):
                technique.extend(evaluate_technique(corner, cur, thresholds or Thresholds()))
            print("\n".join(_tip_lines(technique, tracker.update(technique))))
            continue
        print(header)

        current = analyse(lap, reference.corners, envelope)
        delta = delta_curve(lap, reference.lap)
        raw = evaluate_lap(
            current=current,
            reference=reference.metrics,
            corners=reference.corners,
            delta=delta,
            spacing=spacing,
            thresholds=thresholds,
        )
        # Same two stages the engine runs, in the same order, so the shown column here
        # is what the driver would actually have seen for this session.
        roots = root_causes(raw)
        shown = tracker.update(roots)

        if show_metrics:
            print("\n".join(_metric_table(reference.corners, current, reference.metrics)))
            windows = phase_windows(reference.corners, reference.metrics, len(delta), spacing)
            print("    " + _worst_corners(reference.corners, windows, delta))
        print("\n".join(_tip_lines(raw, shown, roots)))

    return 0


def _worst_corners(
    corners: list[Corner],
    windows: list[dict[Phase, tuple[int, int]]],
    delta: np.ndarray,
    limit: int = 3,
) -> str:
    """Where the lap actually went, regardless of whether a rule explained it.

    A corner that costs time but produces no tip is the most useful thing this report
    can surface: it means the metrics do not yet describe the mistake being made. Uses
    `corner_cost` over the same windows the rules ranked on — measuring them
    differently made the report contradict its own tips.
    """
    costs = [(corner_cost(delta, w), c.number) for c, w in zip(corners, windows, strict=True)]
    worst = sorted(costs, reverse=True)[:limit]
    return "worst: " + ", ".join(f"corner {n} -{cost:.2f}s" for cost, n in worst)
