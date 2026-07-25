"""The seam that keeps the analysis core platform-independent.

Shared memory is Windows-only, but nothing downstream of this module may know
that. Every source is an iterator of `TelemetryFrame` plus a `SessionInfo`.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol, runtime_checkable

from race_master.telemetry.frame import SessionInfo, TelemetryFrame


@runtime_checkable
class TelemetrySource(Protocol):
    @property
    def session(self) -> SessionInfo:
        """Session context. Only valid once iteration has started."""
        ...

    def __iter__(self) -> Iterator[TelemetryFrame]:
        """Yield frames until the session ends. May block between frames."""
        ...

    def close(self) -> None: ...
