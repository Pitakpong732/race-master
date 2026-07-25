"""Time delta against a reference lap.

Defined in the distance domain: `delta(d) = t_current(d) - t_reference(d)`, i.e.
"how much longer did I take to reach this point on track". Positive is slower.

The derivative of this curve is what makes corner-by-corner coaching possible: time
is not lost at a point, it is lost across a stretch, and `time_lost` measures exactly
how much a given stretch cost.
"""

from __future__ import annotations

import numpy as np

from race_master.core.lap import Lap


def delta_curve(current: Lap, reference: Lap) -> np.ndarray:
    if current.distance.shape != reference.distance.shape:
        raise ValueError(
            "laps are on different distance grids — they cannot be compared "
            f"({current.distance.shape} vs {reference.distance.shape})"
        )
    return current.time - reference.time


def time_lost(delta: np.ndarray, start_index: int, end_index: int) -> float:
    """Time surrendered between two grid positions.

    This is a difference of the delta curve, not a sum: the delta already
    accumulates, so subtracting the endpoints isolates this segment's contribution
    and cancels everything the driver lost before entering it.
    """
    return float(delta[end_index] - delta[start_index])
