"""The lap everything is measured against.

A `ReferenceLap` bundles a lap with its corner segmentation and metrics, so the
segmentation is computed once and shared by every comparison against it.

Persistence stores only the lap arrays. Corners and metrics are re-derived on load
because detection is deterministic — caching them would just create a way for a
stored segmentation to drift out of sync with a tuned threshold.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from race_master.analysis.corners import Corner, detect_corners
from race_master.analysis.grip import GripEnvelope, envelope_from
from race_master.analysis.metrics import CornerMetrics, analyse
from race_master.core.lap import Lap

_ARRAYS = (
    "distance",
    "time",
    "speed",
    "throttle",
    "brake",
    "steering",
    "lateral_accel",
    "longitudinal_accel",
)


@dataclass(frozen=True)
class ReferenceLap:
    lap: Lap
    corners: list[Corner]
    metrics: list[CornerMetrics]
    envelope: GripEnvelope | None = None
    """What the car was measured doing. Carried with the reference because it is the
    same shape of knowledge — derived once, reused for every comparison — and because
    a reference from a different car must never lend its grip limits to this one."""

    @classmethod
    def from_lap(cls, lap: Lap, envelope: GripEnvelope | None = None) -> ReferenceLap:
        """Segment a lap and measure it.

        Falling back to a single-lap envelope is a last resort, not the normal path:
        it is what a reference loaded from disk gets, since only the lap arrays are
        stored, and it holds only until the first lap of the new session completes.
        Callers that have a session-wide envelope must pass it.
        """
        corners = detect_corners(lap)
        envelope = envelope or envelope_from([lap])
        return cls(
            lap=lap,
            corners=corners,
            metrics=analyse(lap, corners, envelope),
            envelope=envelope,
        )

    @property
    def lap_time(self) -> float:
        return self.lap.lap_time


class BestLapSelector:
    """Keeps the fastest lap seen this session as the reference.

    Deliberately naive: the driver's own best clean lap is the reference that
    produces advice they can actually act on. Comparing a novice against an alien's
    lap yields deltas so large that every corner looks equally wrong.
    """

    def __init__(self, initial: ReferenceLap | None = None) -> None:
        self._best = initial

    @property
    def reference(self) -> ReferenceLap | None:
        return self._best

    def offer(self, lap: Lap, envelope: GripEnvelope | None = None) -> bool:
        """Returns True if this lap became the new reference.

        The envelope is passed in rather than derived here, because the car's limits
        belong to the whole session and deriving them from this one lap is what made
        the live and offline paths disagree.
        """
        if self._best is None or lap.lap_time < self._best.lap_time:
            self._best = ReferenceLap.from_lap(lap, envelope)
            return True
        return False


def _key(track: str, vehicle: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", f"{track}__{vehicle}".lower()).strip("-")


class ReferenceStore:
    """Per-(track, car) reference laps on disk.

    Keyed by both because a reference from a different car is worse than none: the
    braking points and apex speeds belong to a machine the driver is not in.
    """

    def __init__(self, root: Path) -> None:
        self._root = root

    def path(self, track: str, vehicle: str) -> Path:
        return self._root / f"{_key(track, vehicle)}.npz"

    def save(self, track: str, vehicle: str, reference: ReferenceLap) -> Path | None:
        """Store this lap if it is the fastest yet seen here, and say whether it was.

        The guard is what makes the store an all-time best rather than a record of
        whichever session exited last. A session that starts without a usable
        reference — a fresh install, or a file this build cannot read — promotes its
        own first flying lap, and without the comparison that lap would overwrite a
        genuinely faster one on exit.

        The cost is that a fluke lap sticks: one cut corner or a tow down the Kemmel
        becomes a reference nothing beats. That is recoverable by deleting the file,
        whereas a silently lost personal best is not, so it is the right way round.
        """
        stored = self.load(track, vehicle)
        if stored is not None and stored.lap_time <= reference.lap_time:
            return None
        path = self.path(track, vehicle)
        path.parent.mkdir(parents=True, exist_ok=True)
        lap = reference.lap
        np.savez_compressed(
            path,
            lap_number=lap.lap_number,
            **{name: getattr(lap, name) for name in _ARRAYS},
        )
        return path

    def load(self, track: str, vehicle: str) -> ReferenceLap | None:
        """The stored reference, or None if there isn't a usable one.

        A file written before `_ARRAYS` grew is missing columns, and treating that as
        "no reference yet" is the right answer: the driver loses one lap re-learning
        it, whereas raising would stop the overlay from opening at all — on the rig,
        mid-session, over a cache that is cheap to rebuild.
        """
        path = self.path(track, vehicle)
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as data:
            if not set(_ARRAYS).issubset(data.files):
                return None
            lap = Lap(
                lap_number=int(data["lap_number"]),
                **{name: data[name] for name in _ARRAYS},
            )
        return ReferenceLap.from_lap(lap)
