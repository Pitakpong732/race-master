"""Live telemetry from Le Mans Ultimate via the rF2 shared memory plugin.

Windows only. Nothing in this module may be imported at package scope — see
`telemetry/__init__.py`.

Two buffers are read and fused: the *telemetry* buffer for the driver inputs and
physics, and the *scoring* buffer for `lap_distance` (which lives only there) and
for identifying the local player. Both layouts are transcribed in `rf2_structs.py`
and carry a LAYOUT WARNING: they are verified by arithmetic, not yet against a
running game. `race-master probe` is the check that converts that into a fact — run
it before trusting live output. See `docs/windows-spike.md`.
"""

from __future__ import annotations

import ctypes
import mmap
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TypeVar

from race_master.telemetry import rf2_structs as rf2
from race_master.telemetry.frame import SessionInfo, TelemetryFrame

# PEP 695 `def m[T]` syntax is 3.12+, but this project targets 3.11 — so a classic
# TypeVar it is. Bound to Structure so `_read_at` returns the concrete struct type.
_S = TypeVar("_S", bound=ctypes.Structure)

_SEQLOCK_RETRIES = 8

_POLL_INTERVAL = 0.001
"""Seconds to idle between polls when the game has not produced a new physics tick.
Small enough that a 60Hz stream is never throttled, large enough not to pin a core."""

_MAX_READ_FAILURES = 2000
"""Consecutive unreadable polls (~2s at the poll interval) before we treat the
session as gone and stop iterating. A torn read is normal; thousands in a row means
the writer has stopped — the game closed, or dropped back to the monitor."""

_MIN_TRACK_LENGTH = 200.0
"""Metres. Below this the scoring buffer almost certainly holds no live session — an
empty (zeroed) mapping reads as track length 0, and Windows hands out a zero-filled
mapping when the plugin is not running. Refusing here turns that into a clear error
instead of a lap where distance never advances."""


class SharedMemoryUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class TelemetrySnapshot:
    """A torn-free read of the local player's telemetry entry."""

    id: int
    """`mID` — the slot this entry belongs to. Cross-checked against the scoring
    buffer's player entry so we never coach on the wrong car's inputs."""

    elapsed_time: float
    lap_number: int
    lap_start_et: float
    vehicle_name: str
    track_name: str
    speed: float
    gear: int
    rpm: float
    throttle: float
    brake: float
    steering: float
    local_accel_x: float
    local_accel_z: float


class TelemetryReader:
    """Reads `$rFactor2SMMP_Telemetry$` with seqlock retry.

    The plugin writes without locking, so a naive read can straddle an update and
    return a frame stitched from two different physics ticks. We read the version
    counters either side of the payload and retry when they disagree.
    """

    _mm: mmap.mmap
    """Declared here because the Windows guard below makes the assignment
    unreachable to a type checker running on any other platform."""

    def __init__(self, name: str = rf2.TELEMETRY_MMAP) -> None:
        if sys.platform != "win32":
            raise SharedMemoryUnavailable(
                "Shared memory telemetry is Windows-only. Use --replay or --demo elsewhere."
            )
        size = rf2.VEHICLE_ARRAY_OFFSET + ctypes.sizeof(rf2.VehicleTelemetry)
        try:
            # tagname= opens an existing named mapping created by the plugin.
            self._mm = mmap.mmap(-1, size, tagname=name)  # type: ignore[call-overload]
        except OSError as exc:
            raise SharedMemoryUnavailable(
                f"Could not open {name}. Is LMU running, and is the rF2 Shared Memory "
                "Map Plugin installed in the game's Plugins/ directory and enabled?"
            ) from exc

    def read(self) -> TelemetrySnapshot | None:
        """Return a consistent snapshot, or None if the writer never settled."""
        for _ in range(_SEQLOCK_RETRIES):
            header = rf2.BufferHeader.from_buffer_copy(self._mm, 0)
            vehicle = rf2.VehicleTelemetry.from_buffer_copy(self._mm, rf2.VEHICLE_ARRAY_OFFSET)
            after = rf2.BufferHeader.from_buffer_copy(self._mm, 0)
            if (
                header.mVersionUpdateBegin == header.mVersionUpdateEnd
                and header.mVersionUpdateBegin == after.mVersionUpdateBegin
            ):
                return _decode(vehicle)
        return None

    def close(self) -> None:
        self._mm.close()


def _decode(v: rf2.VehicleTelemetry) -> TelemetrySnapshot:
    # mLocalVel is in the car's reference frame; forward is -z in rF2's convention,
    # so road speed is the vector magnitude rather than any single component.
    speed = (v.mLocalVel.x**2 + v.mLocalVel.y**2 + v.mLocalVel.z**2) ** 0.5
    return TelemetrySnapshot(
        id=v.mID,
        elapsed_time=v.mElapsedTime,
        lap_number=v.mLapNumber,
        lap_start_et=v.mLapStartET,
        vehicle_name=v.mVehicleName.decode("utf-8", "replace").strip("\x00"),
        track_name=v.mTrackName.decode("utf-8", "replace").strip("\x00"),
        speed=speed,
        gear=v.mGear,
        rpm=v.mEngineRPM,
        throttle=v.mUnfilteredThrottle,
        brake=v.mUnfilteredBrake,
        steering=v.mUnfilteredSteering,
        local_accel_x=v.mLocalAccel.x,
        local_accel_z=v.mLocalAccel.z,
    )


@dataclass(frozen=True)
class ScoringSnapshot:
    """The scoring context plus the local player's entry, torn-free."""

    track_name: str
    track_length: float
    """`ScoringInfo.mLapDist` — the length of the circuit, in metres."""

    num_vehicles: int
    player_id: int
    lap_distance: float
    """The player's `mLapDist` — distance travelled along the centreline this lap."""

    is_player: bool
    control: int


def _select_player(vehicles: Sequence[rf2.VehicleScoring]) -> int | None:
    """Index of the local player in a scoring vehicle list, or None.

    `mIsPlayer` is the authoritative flag; `mControl == 0` (local player in control)
    is the fallback for the moments it is not yet set. Pure and struct-only so it can
    be tested without a game — the player-index question is decided here, not by
    assuming slot 0.
    """
    for i, v in enumerate(vehicles):
        if v.mIsPlayer:
            return i
    for i, v in enumerate(vehicles):
        if v.mControl == 0:
            return i
    return None


class ScoringReader:
    """Reads `$rFactor2SMMP_Scoring$` with the same seqlock discipline as telemetry.

    Unlike the telemetry buffer, the vehicle array here is fully strideable because
    `VehicleScoring` is transcribed in full, so we can scan for the player rather
    than assuming an index.
    """

    _mm: mmap.mmap

    def __init__(self, name: str = rf2.SCORING_MMAP) -> None:
        if sys.platform != "win32":
            raise SharedMemoryUnavailable(
                "Shared memory telemetry is Windows-only. Use --replay or --demo elsewhere."
            )
        stride = ctypes.sizeof(rf2.VehicleScoring)
        size = rf2.SCORING_VEHICLE_ARRAY_OFFSET + rf2.MAX_VEHICLES * stride
        try:
            self._mm = mmap.mmap(-1, size, tagname=name)  # type: ignore[call-overload]
        except OSError as exc:
            raise SharedMemoryUnavailable(
                f"Could not open {name}. Is LMU running, and is the rF2 Shared Memory "
                "Map Plugin installed in the game's Plugins/ directory and enabled?"
            ) from exc
        self._player_index: int | None = None

    def _read_at(self, struct: type[_S], offset: int) -> _S | None:
        """Seqlock-guarded copy of one struct at a fixed offset."""
        for _ in range(_SEQLOCK_RETRIES):
            header = rf2.BufferHeader.from_buffer_copy(self._mm, 0)
            payload = struct.from_buffer_copy(self._mm, offset)
            after = rf2.BufferHeader.from_buffer_copy(self._mm, 0)
            if (
                header.mVersionUpdateBegin == header.mVersionUpdateEnd
                and header.mVersionUpdateBegin == after.mVersionUpdateBegin
            ):
                return payload
        return None

    def _vehicle(self, index: int) -> rf2.VehicleScoring | None:
        offset = rf2.SCORING_VEHICLE_ARRAY_OFFSET + index * ctypes.sizeof(rf2.VehicleScoring)
        return self._read_at(rf2.VehicleScoring, offset)

    def read(self) -> ScoringSnapshot | None:
        """Locate the player and return its lap distance, or None if unreadable.

        The player's array index is cached after the first scan and reused, but the
        cached entry's `mID` is re-checked every read; if the slot has been reassigned
        (someone left the session) the scan runs again. This keeps the per-frame cost
        to a single struct copy in the common case.
        """
        info = self._read_at(rf2.ScoringInfo, rf2.SCORING_INFO_OFFSET)
        if info is None:
            return None
        count = max(0, min(info.mNumVehicles, rf2.MAX_VEHICLES))

        player = None
        if self._player_index is not None and self._player_index < count:
            cached = self._vehicle(self._player_index)
            if cached is not None and (cached.mIsPlayer or cached.mControl == 0):
                player = cached

        if player is None:
            # Keep the real array index alongside each entry: a torn read can drop an
            # element, so the position in the filtered list is not the array index we
            # must cache and re-read next frame.
            pairs = [(i, v) for i in range(count) if (v := self._vehicle(i)) is not None]
            position = _select_player([v for _, v in pairs])
            if position is None:
                self._player_index = None
                return None
            self._player_index, player = pairs[position]

        return ScoringSnapshot(
            track_name=info.mTrackName.decode("utf-8", "replace").strip("\x00"),
            track_length=info.mLapDist,
            num_vehicles=count,
            player_id=player.mID,
            lap_distance=player.mLapDist,
            is_player=bool(player.mIsPlayer),
            control=player.mControl,
        )

    def close(self) -> None:
        self._mm.close()


def _frame_from(tel: TelemetrySnapshot, lap_distance: float) -> TelemetryFrame:
    """Fuse a telemetry snapshot with the scoring lap distance into one frame.

    Sign conventions match the rest of the pipeline, which was tuned against
    `synthetic.py`, NOT against `frame.py`'s docstrings (they disagree — see below):

    - `lateral_accel` positive = left turn. `corners.py` labels a corner left when
      mean curvature (a_lat / v^2) is positive, and `synthetic.py` emits positive
      a_lat in left corners. LMU's local +x points out the *left* of the car (per its
      shipped InternalsPlugin.hpp coordinate note), so `mLocalAccel.x` already carries
      that sign — a left corner pushes the car's frame +x, giving positive a_lat.
    - `longitudinal_accel` positive = speeding up. Forward is LMU's local -z (its +z
      points out the back), hence the negation. Not stored on `Lap`, so nothing
      downstream reads it yet.
    - `steering` passed through as-is; only its variance-of-rate is ever used, which
      no global sign can change.
    """
    return TelemetryFrame(
        elapsed_time=tel.elapsed_time,
        lap_number=tel.lap_number,
        lap_distance=lap_distance,
        speed=tel.speed,
        throttle=tel.throttle,
        brake=tel.brake,
        steering=tel.steering,
        gear=tel.gear,
        rpm=tel.rpm,
        lateral_accel=tel.local_accel_x,
        longitudinal_accel=-tel.local_accel_z,
    )


def probe() -> int:
    """Validate the struct layout against a running game. Returns a process exit code.

    This is the tool that converts the LAYOUT WARNING in `rf2_structs` into a fact.
    A wrong offset produces values that are *structurally* fine but physically
    absurd, so we check physics rather than parse success.
    """
    try:
        reader = TelemetryReader()
    except SharedMemoryUnavailable as exc:
        print(f"FAIL  {exc}")
        return 2

    snapshot = reader.read()
    reader.close()
    if snapshot is None:
        print("FAIL  buffer never settled — the writer may be stalled, or the header is misread.")
        return 2

    checks = [
        ("throttle in 0..1", 0.0 <= snapshot.throttle <= 1.0, snapshot.throttle),
        ("brake in 0..1", 0.0 <= snapshot.brake <= 1.0, snapshot.brake),
        ("steering in -1..1", -1.0 <= snapshot.steering <= 1.0, snapshot.steering),
        ("speed under 150 m/s", 0.0 <= snapshot.speed < 150.0, snapshot.speed),
        ("gear in -1..9", -1 <= snapshot.gear <= 9, snapshot.gear),
        ("rpm under 20000", 0.0 <= snapshot.rpm < 20000.0, snapshot.rpm),
        ("track name is text", snapshot.track_name.isprintable(), snapshot.track_name),
        ("vehicle name is text", snapshot.vehicle_name.isprintable(), snapshot.vehicle_name),
    ]

    # The scoring buffer is where lap_distance lives and where the player is
    # authoritatively identified — the two things the telemetry buffer cannot give us.
    # A wrong offset here corrupts the entire distance domain, so it is probed too.
    try:
        scoring_reader = ScoringReader()
        scoring = scoring_reader.read()
        scoring_reader.close()
    except SharedMemoryUnavailable as exc:
        print(f"FAIL  {exc}")
        return 2

    if scoring is None:
        print("FAIL  scoring buffer never settled or has no local player on track.")
        return 2

    checks += [
        (
            "track length 200m..30km",
            _MIN_TRACK_LENGTH <= scoring.track_length <= 30_000.0,
            scoring.track_length,
        ),
        (
            "lap dist in 0..track len",
            0.0 <= scoring.lap_distance <= scoring.track_length + 10.0,
            scoring.lap_distance,
        ),
        ("num vehicles >= 1", scoring.num_vehicles >= 1, scoring.num_vehicles),
        (
            "player is telemetry[0]",
            scoring.player_id == snapshot.id,
            (snapshot.id, scoring.player_id),
        ),
    ]

    failed = 0
    for label, ok, value in checks:
        print(f"{'ok  ' if ok else 'FAIL'}  {label:<24} {value!r}")
        failed += not ok

    if failed:
        print(
            f"\n{failed} check(s) failed. The struct layout in rf2_structs.py does not match "
            "this build of LMU — re-derive the offsets before using live telemetry."
        )
        return 1
    print(
        "\nLayout looks correct. Drive a lap and re-run to confirm values track your "
        "inputs, and that lap distance climbs then wraps to ~0 at the line."
    )
    return 0


class SharedMemorySource:
    """The live source: telemetry inputs fused with the scoring buffer's lap distance.

    Construction is where the assumptions are checked, so a misconfigured rig fails
    immediately with an explanation rather than producing a silently wrong lap:

    - both mappings must open and settle,
    - a local player must be present (identified from scoring, not assumed),
    - the scoring player and telemetry index 0 must be the same car (`mID`), because
      the pedals come from telemetry[0] while the lap distance comes from scoring —
      if they disagree we would coach one car's inputs against another's position,
    - the track length must be plausible, which also rejects the zero-filled mapping
      Windows hands back when the plugin is not running.
    """

    def __init__(self) -> None:
        self._telemetry = TelemetryReader()
        try:
            self._scoring = ScoringReader()
        except BaseException:
            self._telemetry.close()
            raise
        self._closed = False

        tel = self._telemetry.read()
        scoring = self._scoring.read()
        if tel is None or scoring is None:
            self.close()
            raise SharedMemoryUnavailable(
                "Shared memory is open but not settling — start a session and get a car "
                "on track, then try again. Run `race-master probe` to see which buffer."
            )
        if scoring.track_length < _MIN_TRACK_LENGTH:
            self.close()
            raise SharedMemoryUnavailable(
                f"Scoring reports a track length of {scoring.track_length:.0f} m, which is "
                "not a live session. Is LMU running with a car on track?"
            )
        if tel.id != scoring.player_id:
            self.close()
            raise SharedMemoryUnavailable(
                f"The local player is scoring entry mID={scoring.player_id}, but telemetry "
                f"index 0 is mID={tel.id}. Reading telemetry[0] would coach a different "
                "car's inputs. The fix is to transcribe the full rF2VehicleTelemetry struct "
                "so the telemetry array can be strided and matched by mID (see rf2_structs.py)."
            )

        self._session = SessionInfo(
            track_name=scoring.track_name or tel.track_name,
            vehicle_name=tel.vehicle_name,
            track_length=scoring.track_length,
        )
        self._player_id = tel.id

    @property
    def session(self) -> SessionInfo:
        return self._session

    def __iter__(self) -> Iterator[TelemetryFrame]:
        """Yield one frame per new physics tick until the session ends or `close()`.

        Frames are keyed off `elapsed_time`: the plugin is polled faster than it
        updates, so we skip repeats rather than emit duplicates that would flatten
        the distance grid. Blocks (via short sleeps) between ticks, as the protocol
        allows — a live source is paced by the game, not the consumer.
        """
        last_et = -1.0
        failures = 0
        while not self._closed:
            tel = self._telemetry.read()
            if tel is None:
                failures += 1
                if failures >= _MAX_READ_FAILURES:
                    return
                time.sleep(_POLL_INTERVAL)
                continue
            failures = 0

            if tel.elapsed_time <= last_et:
                time.sleep(_POLL_INTERVAL)
                continue

            scoring = self._scoring.read()
            if scoring is None or scoring.player_id != self._player_id:
                # Lost the player (pit/reset/left the session). Wait for it to return
                # rather than emitting a frame with no valid lap distance.
                time.sleep(_POLL_INTERVAL)
                continue

            last_et = tel.elapsed_time
            yield _frame_from(tel, scoring.lap_distance)

    def close(self) -> None:
        self._closed = True
        self._telemetry.close()
        self._scoring.close()
