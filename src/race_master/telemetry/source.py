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

    def stop(self) -> None:
        """Ask iteration to finish, from any thread. Must not block or release anything.

        Separate from `close` because a live source blocks waiting for the game's next
        physics tick, and a paused or exited game never sends one — so a consumer that
        can only ask *between* frames waits forever for a frame that is not coming.
        This is the one call that may cross threads, which is also why it must not
        unmap anything: the reading thread may be mid-read. `close` does that, on the
        thread that was iterating.
        """
        ...

    def close(self) -> None:
        """Release resources. Called by the consumer once iteration has finished."""
        ...
