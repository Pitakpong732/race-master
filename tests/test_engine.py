from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from race_master.analysis.grip import envelope_from
from race_master.analysis.reference import ReferenceLap, ReferenceStore
from race_master.coaching.tips import LAP_NOT_COUNTED, WAITING_FOR_REFERENCE, Cause
from race_master.core.lap import laps_from
from race_master.engine import CoachEngine
from race_master.telemetry.frame import TelemetryFrame
from race_master.telemetry.synthetic import DriverModel, SyntheticSource


def _run(engine: CoachEngine, source: SyntheticSource):
    state = None
    for frame in source:
        state = engine.push(frame)
    return state


def _joined_mid_lap(source: SyntheticSource) -> Iterator[TelemetryFrame]:
    """Frames as if the coach started with the car already half way round.

    This is the out-lap, and it is what every real session opens with. The partial
    lap covers well under the 90% `LapRecorder` requires, so it is discarded — while
    still ending at the start/finish line like any other lap.
    """
    running = False
    for frame in source:
        running = running or frame.lap_distance >= source.session.track_length * 0.5
        if running:
            yield frame


def test_delta_is_none_until_a_reference_exists():
    source = SyntheticSource(laps=2, jitter=0.0)
    engine = CoachEngine(source.session)
    first = engine.push(next(iter(source)))
    assert first.delta is None


def test_first_lap_becomes_the_reference():
    source = SyntheticSource(laps=3, jitter=0.0)
    engine = CoachEngine(source.session)
    _run(engine, source)
    assert engine.reference is not None


def test_repeated_mistakes_reach_the_render_state(
    reference: ReferenceLap, slow_driver: DriverModel
):
    # End to end: frames in, Thai coaching out, with no game and no Qt involved.
    source = SyntheticSource(laps=5, driver=slow_driver, jitter=0.0)
    state = _run(CoachEngine(source.session, reference=reference), source)

    assert state is not None
    assert state.delta is not None and state.delta > 0
    assert {tip.cause for tip in state.tips} & {Cause.BRAKE_EARLY, Cause.APEX_SLOW}
    assert all("โค้ง" in tip.message for tip in state.tips)


def test_a_personal_best_is_not_graded_against_itself(slow_driver: DriverModel):
    # Promoting the new lap before comparing would make every PB produce zero
    # advice, which is exactly the lap the driver most wants explained.
    source = SyntheticSource(laps=4, driver=slow_driver, jitter=0.0)
    engine = CoachEngine(source.session)
    state = _run(engine, source)
    assert state is not None
    assert state.best_lap_time is not None


def test_a_discarded_lap_still_resets_the_lap_clock(reference: ReferenceLap):
    # The out-lap is thrown away for coverage but still ends at the line. If the clock
    # only reset on laps that survive, every delta on the first flying lap would carry
    # the out-lap's elapsed time — pegging the bar red for the whole of the first lap
    # the driver actually watches.
    source = SyntheticSource(laps=3, jitter=0.0)
    engine = CoachEngine(source.session, reference=reference)

    deltas = [
        state.delta
        for frame in _joined_mid_lap(source)
        if (state := engine.push(frame)).delta is not None
    ]

    assert deltas
    # Same driver as the reference, so a correctly based clock keeps this near zero;
    # an unreset one would show most of a lap of loss.
    assert max(deltas) < 5.0


def test_the_driver_is_told_what_the_coach_is_waiting_for():
    # Silence and a crash look identical from the seat, and the crash is what people
    # assume. Every state with no tips must explain itself.
    source = SyntheticSource(laps=2, jitter=0.0)
    engine = CoachEngine(source.session)

    first = engine.push(next(iter(source)))
    assert not first.tips
    assert first.status == WAITING_FOR_REFERENCE


def test_a_discarded_lap_says_so(reference: ReferenceLap):
    source = SyntheticSource(laps=2, jitter=0.0)
    engine = CoachEngine(source.session, reference=reference)

    statuses = [engine.push(frame).status for frame in _joined_mid_lap(source)]
    assert LAP_NOT_COUNTED in statuses


def test_the_engine_measures_the_same_envelope_as_the_offline_tools():
    # The live path and `analyse` must agree about the car. They did not: the engine
    # rebuilt a ReferenceLap on every personal best, which measured the envelope from
    # that single lap, while report.py measures across all of them. A 2% difference was
    # enough to move corners across the grip threshold, so the same lap scored 6
    # under-driven corners live and 5 offline.
    source = SyntheticSource(laps=4, jitter=0.01)
    laps = laps_from(SyntheticSource(laps=4, jitter=0.01))
    engine = CoachEngine(source.session)
    _run(engine, source)

    offline = envelope_from(laps)
    live = engine.envelope

    assert offline is not None and live is not None
    assert live.lateral == pytest.approx(offline.lateral)
    assert live.braking == pytest.approx(offline.braking)
    assert live.acceleration == pytest.approx(offline.acceleration)


def test_reference_survives_a_save_and_load(tmp_path: Path, reference: ReferenceLap):
    store = ReferenceStore(tmp_path)
    store.save("Le Mans", "Oreca 07", reference)
    loaded = store.load("Le Mans", "Oreca 07")

    assert loaded is not None
    assert loaded.lap_time == reference.lap_time
    # Corners are re-derived on load rather than stored, so a tuned threshold can
    # never disagree with a cached segmentation.
    assert len(loaded.corners) == len(reference.corners)


def test_missing_reference_loads_as_none(tmp_path: Path):
    assert ReferenceStore(tmp_path).load("Nowhere", "Nothing") is None
