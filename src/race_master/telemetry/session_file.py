"""Recording and replaying sessions.

Recorded sessions are the project's real test fixtures: once you have a few laps
from the actual game, every stage after `telemetry/` can be developed offline and
regression-tested against known-good output.

The format is a plain `.npz` of parallel arrays — one column per `TelemetryFrame`
field — so it needs no dependency beyond numpy and stays readable from a notebook.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np

from race_master.telemetry.frame import SessionInfo, TelemetryFrame
from race_master.telemetry.source import TelemetrySource

_COLUMNS = tuple(f.name for f in fields(TelemetryFrame))


class RecordingSource:
    """Decorates a source, passing frames through while buffering them to disk.

    A decorator rather than a separate capture mode so recording composes with
    everything else: you can coach and record in the same session, and the overlay
    still sees every frame in real time.
    """

    def __init__(self, source: TelemetrySource, path: Path) -> None:
        self._source = source
        self._path = path
        self._buffer: list[tuple[float, ...]] = []

    @property
    def session(self) -> SessionInfo:
        return self._source.session

    def __iter__(self) -> Iterator[TelemetryFrame]:
        try:
            for frame in self._source:
                self._buffer.append(tuple(getattr(frame, c) for c in _COLUMNS))
                yield frame
        finally:
            self.flush()

    def flush(self) -> None:
        if self._buffer:
            write(self._path, self.session, self._buffer)
            self._buffer = []

    def close(self) -> None:
        self.flush()
        self._source.close()


def write(path: Path, session: SessionInfo, rows: list[tuple[float, ...]]) -> None:
    columns = np.asarray(rows, dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Typed loosely on purpose: savez_compressed takes a real `allow_pickle` keyword,
    # so unpacking a narrowly-typed dict into it trips the type checker.
    payload: dict[str, Any] = {name: columns[:, i] for i, name in enumerate(_COLUMNS)}
    payload["track_name"] = session.track_name
    payload["vehicle_name"] = session.vehicle_name
    payload["track_length"] = session.track_length
    np.savez_compressed(path, **payload)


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

    def close(self) -> None:
        return None
