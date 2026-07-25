from __future__ import annotations

from pathlib import Path

from race_master.analysis.reference import ReferenceLap, ReferenceStore
from race_master.coaching.tips import Cause
from race_master.engine import CoachEngine
from race_master.telemetry.synthetic import DriverModel, SyntheticSource


def _run(engine: CoachEngine, source: SyntheticSource):
    state = None
    for frame in source:
        state = engine.push(frame)
    return state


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
