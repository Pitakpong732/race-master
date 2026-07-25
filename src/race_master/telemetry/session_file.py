"""Recording and replaying sessions.

Recorded sessions are the project's real test fixtures: once you have a few laps
from the actual game, every stage after `telemetry/` can be developed offline and
regression-tested against known-good output.

The format is a plain `.npz` of parallel arrays — one column per `TelemetryFrame`
field — so it needs no dependency beyond numpy and stays readable from a notebook.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from race_master.telemetry.frame import SessionInfo, TelemetryFrame
from race_master.telemetry.source import TelemetrySource

_COLUMNS = tuple(f.name for f in fields(TelemetryFrame))

DEFAULT_SESSIONS_DIR = Path("sessions")


def default_path(session: SessionInfo, root: Path = DEFAULT_SESSIONS_DIR) -> Path:
    """A self-describing filename for a session about to be recorded.

    Resolved to the second, which is as unique as this needs to be — two recordings
    cannot realistically be started within the same second by someone climbing into a
    car.

    Exists so that starting a recording needs no decision. Reusing a path is not a
    harmless mistake here — `RecordingSource` begins with an empty buffer and its first
    checkpoint overwrites whatever was there, so a second session silently destroys the
    first, and laps cannot be re-driven.

    The track goes in the name because a directory of timestamps tells you nothing when
    you are looking for the Spa runs three weeks later. The timestamp is built here
    rather than in a launcher script: `%DATE%` in a Windows batch file is formatted by
    the system locale, and on a non-English install it produces names that neither sort
    nor parse.
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    track = re.sub(r"[^a-z0-9]+", "-", session.track_name.lower()).strip("-") or "session"
    return root / f"{track}-{stamp}.npz"


CHECKPOINT_FRAMES = 6000
"""Frames between crash-safety writes — roughly two minutes at 50Hz.

A driven session cannot be driven again. Without checkpoints the entire recording
lives in memory until the source stops cleanly, so a crash, a game hang, or a
killed terminal costs every lap of it. Writing costs a few hundred milliseconds on
the telemetry thread, which drops a handful of frames; that is invisible after
distance-domain resampling, and it is the cheapest insurance available here.
"""


class RecordingSource:
    """Decorates a source, passing frames through while buffering them to disk.

    A decorator rather than a separate capture mode so recording composes with
    everything else: you can coach and record in the same session, and the overlay
    still sees every frame in real time.
    """

    def __init__(
        self, source: TelemetrySource, path: Path, checkpoint: int = CHECKPOINT_FRAMES
    ) -> None:
        self._source = source
        self._path = path
        self._checkpoint = checkpoint
        self._rows: list[tuple[float, ...]] = []
        self._written = 0

    @property
    def session(self) -> SessionInfo:
        return self._source.session

    def __iter__(self) -> Iterator[TelemetryFrame]:
        try:
            for frame in self._source:
                self._rows.append(tuple(getattr(frame, c) for c in _COLUMNS))
                if len(self._rows) - self._written >= self._checkpoint:
                    self.flush()
                yield frame
        finally:
            self.flush()

    def flush(self) -> None:
        """Write everything captured so far. Safe to call repeatedly.

        Rewrites the whole file rather than appending, and keeps the rows: `.npz` has
        no append mode, and dropping the buffer after a checkpoint would make each
        write replace the session with only its most recent slice.
        """
        if not self._rows or len(self._rows) == self._written:
            return
        write(self._path, self.session, self._rows)
        self._written = len(self._rows)

    def stop(self) -> None:
        """Forward the stop to the wrapped source, and write nothing.

        A decorator must not flush here: `stop` can be called from another thread while
        this one is still appending rows, and writing a list mid-append would race. The
        flush happens in `close`, after iteration has actually finished."""
        self._source.stop()

    def close(self) -> None:
        self.flush()
        self._source.close()


def write(path: Path, session: SessionInfo, rows: list[tuple[float, ...]]) -> None:
    """Write a session atomically — a torn file is worse than a stale one.

    Checkpointing writes over a file that already holds good laps, so a crash partway
    through `savez_compressed` would destroy the very recording it exists to protect.
    Writing beside the target and renaming means the previous checkpoint survives
    until a complete one is in place; `os.replace` is atomic on Windows and POSIX.
    """
    columns = np.asarray(rows, dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Typed loosely on purpose: savez_compressed takes a real `allow_pickle` keyword,
    # so unpacking a narrowly-typed dict into it trips the type checker.
    payload: dict[str, Any] = {name: columns[:, i] for i, name in enumerate(_COLUMNS)}
    payload["track_name"] = session.track_name
    payload["vehicle_name"] = session.vehicle_name
    payload["track_length"] = session.track_length

    temp = path.with_name(path.name + ".partial")
    try:
        # Handed an open file rather than a path: given a path, savez_compressed
        # appends ".npz" to any name that lacks it, so it would write to
        # "<name>.partial.npz" and leave the rename pointing at nothing.
        with temp.open("wb") as handle:
            np.savez_compressed(handle, **payload)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class ReplaySource:
    """Replays a recorded session as fast as the consumer can take it.

    Deliberately does not sleep between frames: tests and offline analysis want
    the whole session immediately. Real-time pacing belongs in the runner, not here.
    """

    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            self._session = SessionInfo(
                track_name=str(data["track_name"]),
                vehicle_name=str(data["vehicle_name"]),
                track_length=float(data["track_length"]),
            )
            self._columns = {name: data[name] for name in _COLUMNS}

    @property
    def session(self) -> SessionInfo:
        return self._session

    def __iter__(self) -> Iterator[TelemetryFrame]:
        cols = self._columns
        for i in range(len(cols["elapsed_time"])):
            yield TelemetryFrame(
                elapsed_time=float(cols["elapsed_time"][i]),
                lap_number=int(cols["lap_number"][i]),
                lap_distance=float(cols["lap_distance"][i]),
                speed=float(cols["speed"][i]),
                throttle=float(cols["throttle"][i]),
                brake=float(cols["brake"][i]),
                steering=float(cols["steering"][i]),
                gear=int(cols["gear"][i]),
                rpm=float(cols["rpm"][i]),
                lateral_accel=float(cols["lateral_accel"][i]),
                longitudinal_accel=float(cols["longitudinal_accel"][i]),
            )

    def stop(self) -> None:
        """No-op: replay never blocks, so the consumer's per-frame check always runs."""
        return None

    def close(self) -> None:
        return None
