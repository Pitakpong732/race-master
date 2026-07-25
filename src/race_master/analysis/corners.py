"""Finding the corners.

Segmentation is derived from **curvature**, not steering angle. Steering angle
depends on the car, the steering rack and the setup, so a steering-based threshold
would need retuning for every vehicle. Curvature (kappa = a_lat / v^2) is a property
of the line the car actually took, and is comparable across cars and tracks.

Corners are detected **once, from the reference lap**, and that segmentation is then
reused for every comparison lap. Re-detecting per lap would move the boundaries
whenever the driver took a different line, and metrics measured over shifting
windows cannot be compared.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from race_master.core.distance import smooth
from race_master.core.lap import Lap

MIN_CURVATURE = 0.0025
"""1/m — roughly a 400m radius. Anything flatter is a straight for driving purposes."""

MIN_LENGTH = 25.0
MERGE_GAP = 40.0
"""Corners closer than this are one complex (e.g. a chicane), not two corners.
Coaching them separately produces contradictory advice."""

SMOOTH_WINDOW = 15


@dataclass(frozen=True)
class Corner:
    number: int
    """1-based, in track order. This is what the driver is told."""

    start_index: int
    apex_index: int
    end_index: int
    start: float
    apex: float
    end: float
    direction: int
    """+1 left, -1 right."""

    min_radius: float


def curvature(lap: Lap, window: int = SMOOTH_WINDOW) -> np.ndarray:
    """Signed curvature in 1/m, smoothed.

    Speed is floored before the division: at a standstill v^2 approaches zero and
    curvature explodes, inventing a corner in the pit box.
    """
    v = np.maximum(lap.speed, 5.0)
    return smooth(lap.lateral_accel / v**2, window)


def _regions(mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous True runs as half-open [start, end) index pairs."""
    padded = np.concatenate([[False], mask, [False]])
    edges = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def detect_corners(
    lap: Lap,
    min_curvature: float = MIN_CURVATURE,
    min_length: float = MIN_LENGTH,
    merge_gap: float = MERGE_GAP,
) -> list[Corner]:
    """Segment a reference lap into corners.

    Known limitation: a corner that straddles the start/finish line is split in two,
    because the grid is treated as linear here. Almost every circuit puts the timing
    line on a straight, so this is deferred rather than solved.
    """
    kappa = curvature(lap)
    spacing = float(lap.distance[1] - lap.distance[0])
    regions = _regions(np.abs(kappa) > min_curvature)

    merged: list[list[int]] = []
    for start, end in regions:
        if merged and (start - merged[-1][1]) * spacing < merge_gap:
            merged[-1][1] = end
        else:
            merged.append([start, end])

    corners: list[Corner] = []
    for start, end in merged:
        if (end - start) * spacing < min_length:
            continue
        segment = slice(start, end)
        apex = start + int(np.argmin(lap.speed[segment]))
        peak_kappa = float(np.max(np.abs(kappa[segment])))
        corners.append(
            Corner(
                number=len(corners) + 1,
                start_index=start,
                apex_index=apex,
                end_index=end - 1,
                start=float(lap.distance[start]),
                apex=float(lap.distance[apex]),
                end=float(lap.distance[end - 1]),
                direction=1 if float(np.mean(kappa[segment])) > 0 else -1,
                min_radius=1.0 / peak_kappa if peak_kappa > 0 else float("inf"),
            )
        )
    return corners
