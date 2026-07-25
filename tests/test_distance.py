from __future__ import annotations

import numpy as np

from race_master.core.distance import distance_grid, monotonic, resample, smooth


def test_grid_spans_the_track_without_duplicating_the_line():
    grid = distance_grid(100.0, spacing=1.0)
    assert grid[0] == 0.0
    # The final cell must be one spacing short of the length: distance 100 on a 100m
    # loop is distance 0, and including both would double-count the start/finish line.
    assert grid[-1] == 99.0


def test_monotonic_absorbs_backwards_jitter():
    # Real telemetry steps backwards when the game re-syncs; np.interp returns
    # silent nonsense for non-increasing xp, so this has to be clamped, not trusted.
    noisy = np.array([0.0, 1.0, 0.9, 2.0, 1.5, 3.0])
    assert np.all(np.diff(monotonic(noisy)) >= 0)


def test_resample_clamps_rather_than_extrapolates():
    distance = np.array([10.0, 20.0])
    values = np.array([100.0, 200.0])
    out = resample(distance, values, np.array([0.0, 15.0, 30.0]))
    assert out.tolist() == [100.0, 150.0, 200.0]


def test_smooth_preserves_length_and_wraps():
    values = np.zeros(100)
    values[0] = 1.0
    out = smooth(values, window=5)
    assert len(out) == len(values)
    # A lap is a loop, so energy at index 0 must bleed into the end of the array.
    assert out[-1] > 0
