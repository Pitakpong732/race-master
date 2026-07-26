from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from race_master.analysis.grip import envelope_from
from race_master.analysis.reference import ReferenceLap, ReferenceStore
from race_master.coaching.tips import (
    LAP_NOT_COUNTED,
    LAP_STOPPED_NOT_COUNTED,
    WAITING_FOR_REFERENCE,
    Cause,
    TipKind,
)
from race_master.core.lap import Lap, laps_from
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


def _with_a_stop(source: SyntheticSource, seconds: float = 3.0) -> Iterator[TelemetryFrame]:
    """Frames with the car standing still half way round the first lap.

    Everything after the stop is shifted by the same amount: a stop that costs no
    elapsed time is not a stop, and the lap containing it would be timed by a clock
    that stood still with the car.
    """
    stopped = False
    for frame in source:
        if not stopped and frame.lap_distance >= source.session.track_length / 2:
            stopped = True
            for i in range(1, 11):
                yield replace(frame, elapsed_time=frame.elapsed_time + seconds * i / 10, speed=0.0)
        yield replace(frame, elapsed_time=frame.elapsed_time + (seconds if stopped else 0.0))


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
    assert all("โค้ง" in tip.message for tip in state.tips)

    relative = [tip for tip in state.tips if tip.kind is TipKind.RELATIVE]
    assert relative
    # The generated driver coasts 30 m past every apex, so the exits are where this lap
    # actually loses its time — 1.37s at the worst corner against 0.48s for braking
    # early into it. What reaches the screen must be the expensive half, which is only
    # true now that each half of a corner is costed separately.
    assert relative[0].cause in {Cause.THROTTLE_LATE, Cause.COASTING, Cause.EXIT_SLOW}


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


def test_a_lap_the_car_stopped_during_says_so_and_not_that_it_was_short(reference: ReferenceLap):
    # The two drops are one event to the pipeline and two different sentences to the
    # driver. Telling someone who has just left the pit box that they "did not
    # complete the lap" reads as a broken tool.
    source = SyntheticSource(laps=2, jitter=0.0)
    engine = CoachEngine(source.session, reference=reference)

    statuses = [engine.push(frame).status for frame in _with_a_stop(source)]

    assert LAP_STOPPED_NOT_COUNTED in statuses
    assert LAP_NOT_COUNTED not in statuses


def test_a_dropped_lap_does_not_borrow_the_previous_lap_time(reference: ReferenceLap):
    # `last_lap_time` holds the last lap that counted, so a consumer pairing it with a
    # lap number needs `lap_counted` to avoid reporting a 21-minute stop as a 2:26 —
    # which is exactly what `--headless` printed before the flag existed.
    source = SyntheticSource(laps=2, jitter=0.0)
    engine = CoachEngine(source.session, reference=reference)

    states = [engine.push(frame) for frame in _with_a_stop(source)]

    assert any(not state.lap_counted for state in states)
    assert all(state.last_lap_time is None for state in states if not state.lap_counted)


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


def test_a_personal_best_is_stored_when_it_is_set_not_when_the_session_ends(tmp_path: Path):
    # The overlay's window can be closed, and then no cleanup runs at all. Saving the
    # reference on the way out lost a real 2:25.6 at Spa; it is saved on the lap now.
    store = ReferenceStore(tmp_path)
    source = SyntheticSource(laps=3, jitter=0.0)
    engine = CoachEngine(source.session, on_reference=lambda new: store.save("Spa", "Manthey", new))

    for frame in source:
        engine.push(frame)
        if engine.reference is not None:
            break  # killed the instant the first lap completed

    loaded = store.load("Spa", "Manthey")
    assert engine.reference is not None
    assert loaded is not None
    assert loaded.lap_time == pytest.approx(engine.reference.lap_time)


def test_the_store_keeps_the_fastest_lap_ever_driven(
    tmp_path: Path, reference: ReferenceLap, slow_laps: list[Lap]
):
    # A session that starts without a usable reference promotes its own first lap. If
    # that overwrote the stored one, every unreadable or missing file would quietly
    # cost the driver their best lap instead of one session's coaching.
    slower = ReferenceLap.from_lap(slow_laps[0])
    store = ReferenceStore(tmp_path)

    assert store.save("Spa", "Manthey", slower) is not None
    assert store.save("Spa", "Manthey", reference) is not None
    assert store.save("Spa", "Manthey", slower) is None

    loaded = store.load("Spa", "Manthey")
    assert loaded is not None
    assert loaded.lap_time == pytest.approx(reference.lap_time)
