"""The distance domain.

The single most important idea in this codebase. Telemetry arrives sampled in
*time*, but two laps can only be compared in *distance*: at t = 30s two laps are at
different points on track, so a sample-by-sample comparison is meaningless.

Everything downstream of this module is indexed by metres-along-track. If you find
yourself indexing telemetry by sample number outside `telemetry/`, something has
gone wrong.
"""

from __future__ import annotations

import numpy as np

DEFAULT_SPACING = 1.0
"""Metres per grid cell. 1m is far finer than any real driving error and keeps a
5km track under 5000 cells, so the whole comparison is a handful of vectorised ops."""


def distance_grid(track_length: float, spacing: float = DEFAULT_SPACING) -> np.ndarray:
    return np.arange(0.0, track_length, spacing)


def monotonic(distance: np.ndarray) -> np.ndarray:
    """Force lap distance to be non-decreasing.

    Real telemetry jitters backwards by centimetres when the car is stationary or
    when the game re-syncs. `np.interp` silently returns nonsense for a
    non-increasing `xp`, so this must be applied before any resample.
    """
    return np.maximum.accumulate(distance)


def resample(distance: np.ndarray, values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Project a time-domain signal onto the distance grid.

    Values outside the sampled range are clamped rather than extrapolated. That is
    only ever the first and last metre of a lap — extrapolating a time or speed
    trace past its endpoints does more damage than a flat hold.
    """
    return np.interp(grid, distance, values)


def smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Moving average that preserves length and does not shift the signal.

    Used on curvature before corner detection: raw curvature is noisy enough that
    a bare threshold would split one corner into a dozen fragments.
    """
    if window <= 1:
        return values
    if window % 2 == 0:
        window += 1
    kernel = np.ones(window) / window
    pad = window // 2
    padded = np.concatenate([values[-pad:], values, values[:pad]])  # wrap: a lap is a loop
    return np.convolve(padded, kernel, mode="valid")
