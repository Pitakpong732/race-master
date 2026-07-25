from __future__ import annotations

from dataclasses import fields, replace

import numpy as np
import pytest

from race_master.core.delta import delta_curve, time_lost
from race_master.core.lap import Lap


def test_delta_accumulates_against_a_slower_lap(fast_laps: list[Lap], slow_laps: list[Lap]):
    delta = delta_curve(slow_laps[0], fast_laps[0])
    assert delta[0] == pytest.approx(0.0, abs=1e-6)
    assert delta[-1] > 0
    assert delta[-1] == pytest.approx(slow_laps[0].lap_time - fast_laps[0].lap_time, abs=1e-6)


def test_time_lost_isolates_a_segment(fast_laps: list[Lap], slow_laps: list[Lap]):
    delta = delta_curve(slow_laps[0], fast_laps[0])
    n = len(delta)
    # Segment losses must sum to the total: the delta curve accumulates, so
    # subtracting endpoints cancels everything lost before the segment started.
    halves = time_lost(delta, 0, n // 2) + time_lost(delta, n // 2, n - 1)
    assert halves == pytest.approx(delta[-1], abs=1e-9)


def test_mismatched_grids_are_rejected(fast_laps: list[Lap]):
    lap = fast_laps[0]
    # Shorten every channel, discovered from the dataclass rather than listed, so that
    # adding a channel to `Lap` does not quietly leave this lap ragged.
    truncated = replace(
        lap,
        **{
            f.name: getattr(lap, f.name)[:-10]
            for f in fields(lap)
            if isinstance(getattr(lap, f.name), np.ndarray)
        },
    )
    with pytest.raises(ValueError, match="different distance grids"):
        delta_curve(truncated, lap)


def test_index_of_is_clamped(fast_laps: list[Lap]):
    lap = fast_laps[0]
    assert lap.index_of(-50.0) == 0
    assert lap.index_of(1e9) == len(lap.distance) - 1
    assert np.isclose(lap.distance[lap.index_of(500.0)], 500.0, atol=1.0)
