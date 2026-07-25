"""Live telemetry from Le Mans Ultimate via the rF2 shared memory plugin.

Windows only. Nothing in this module may be imported at package scope — see
`telemetry/__init__.py`.

Two buffers are read and fused: the *telemetry* buffer for the driver inputs and
physics, and the *scoring* buffer for `lap_distance` (which lives only there) and
for identifying the local player. Both layouts are transcribed in `rf2_structs.py`
and were verified against a running game on 2026-07-25 — see the module docstring
there for what that run confirmed, and `docs/windows-spike.md` for what is left.

Three things that run taught us, all of which shape the code below:

- **The player is not at index 0.** In a 19-car session the local driver sat at
  telemetry index 18, behind an AI car. Both vehicle arrays are strided and the
  player is matched by `mID`; nothing here assumes a slot.
- **Opening a mapping proves nothing.** `mmap.mmap(-1, size, tagname=...)` *creates*
  the section when it is missing, so a rig without the plugin gets a private,
  zero-filled buffer and reads zeros forever. `_open_mapping` closes that hole with an
  explicit `OpenFileMapping` check before any read happens.
- **Seqlock retries must yield.** The writer can sit mid-update for longer than a
  tight retry loop takes to spin, which reads as "never settled" when the data is in
  fact fine a moment later.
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

_SEQLOCK_RETRIES = 16

_SEQLOCK_BACKOFF = 0.0002
"""Seconds to yield between seqlock attempts.

Retrying without yielding was the bug behind a probe that reported "buffer never
settled" while LMU was running normally: a diagnostic showed the telemetry counter
advancing at ~50Hz with `mVersionUpdateBegin` one ahead of `mVersionUpdateEnd`, i.e.
the writer parked mid-update. Eight back-to-back reads all land inside that same
window — they take microseconds — so every attempt observed the same torn state and
the read failed even though waiting 200µs would have found it clean. With the yield,
the same buffer settles on 300 of 300 attempts."""

_POLL_INTERVAL = 0.001
"""Seconds to idle between polls when the game has not produced a new physics tick.
Small enough that a 60Hz stream is never throttled, large enough not to pin a core."""

_MAX_READ_FAILURES = 2000
"""Consecutive unreadable polls (~2s at the poll interval) before we treat the
session as gone and stop iterating. A torn read is normal; thousands in a row means
the writer has stopped — the game closed, or dropped back to the monitor."""

_LAP_DIST_BEHIND_LINE = 0.05
"""Fraction of a lap a car may legitimately report *behind* the timing line.

Grid slots and pit exits sit before it, so `mLapDist` is negative there. Kept as a
fraction of track length rather than a fixed metre count because the grid at Le Mans
stretches much further back than the one at a short circuit. Generous enough for any
real starting position, tight enough that a mis-decoded field still fails."""

_MIN_TRACK_LENGTH = 200.0
"""Metres. Below this the scoring buffer almost certainly holds no live session — an
empty (zeroed) mapping reads as track length 0, and Windows hands out a zero-filled
mapping when the plugin is not running. Refusing here turns that into a clear error
instead of a lap where distance never advances."""


class SharedMemoryUnavailable(RuntimeError):
    pass


_FILE_MAP_READ = 0x0004

_PLUGIN_HINT = (
    "Is LMU running with a session loaded, and is the rF2 Shared Memory Map Plugin "
    "installed in the game's Plugins/ directory and enabled in its .ini?"
)


def _open_mapping(name: str, size: int) -> mmap.mmap:
    """Open an existing named section read-only, or raise `SharedMemoryUnavailable`.

    The existence check is the whole point. `mmap.mmap(-1, size, tagname=name)` goes
    through `CreateFileMapping`, which **creates** the section when no such name
    exists instead of failing — so the obvious `except OSError` around it catches
    almost nothing. A rig with the plugin missing, disabled, or not yet writing gets a
    private zero-filled mapping, and every subsequent read succeeds and returns zeros:
    a stationary car at lap distance 0 on a 0 m track. That is exactly the failure a
    coach must never paper over, and it was invisible until `OpenFileMapping` was
    called directly during the 2026-07-25 diagnosis.

    Checking and then mapping is not atomic, but the plugin creates its buffers once
    at game start and holds them, so there is no real race to lose.
    """
    if sys.platform != "win32":
        raise SharedMemoryUnavailable(
            "Shared memory telemetry is Windows-only. Use `demo` or `replay` elsewhere."
        )

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.OpenFileMappingW.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p)
    kernel32.OpenFileMappingW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)

    handle = kernel32.OpenFileMappingW(_FILE_MAP_READ, 0, name)
    if not handle:
        raise SharedMemoryUnavailable(
            f"The shared memory buffer {name} does not exist. {_PLUGIN_HINT}"
        )
    kernel32.CloseHandle(handle)

    try:
        return mmap.mmap(-1, size, tagname=name, access=mmap.ACCESS_READ)  # type: ignore[call-overload]
    except OSError as exc:
        # The section exists but is smaller than the layout says it should be, which
        # means this build's structs are not the ones transcribed in rf2_structs.py.
        raise SharedMemoryUnavailable(
            f"{name} exists but could not be mapped at its expected size of {size} bytes "
            f"({exc}). The struct layout in rf2_structs.py does not match this build of LMU."
        ) from exc


@dataclass(frozen=True)
class TelemetrySnapshot:
    """A torn-free read of the local player's telemetry entry."""

    id: int
    """`mID` — the game's identifier for this car, stable across the session and
    independent of array position. It is what the two buffers are joined on, so that
    we never coach one car's inputs against another car's lap distance."""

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


class _SeqlockReader:
    """Shared open/read/close for both SMMP buffers.

    The plugin writes without locking, so a naive read can straddle an update and
    return data stitched from two different ticks. Both buffers carry the same
    `mVersionUpdateBegin`/`mVersionUpdateEnd` prefix, so the retry discipline is
    identical and only the layout on top of it differs.
    """

    _mm: mmap.mmap
    """Declared here because the Windows guard in `_open_mapping` makes the assignment
    unreachable to a type checker running on any other platform."""

    def __init__(self, name: str, size: int) -> None:
        self._mm = _open_mapping(name, size)

    def header(self) -> rf2.BufferHeader:
        """The raw seqlock header. Unguarded by design — `probe` uses it to report
        whether the writer is live and settled, which is the state a guarded read
        would hide behind a None."""
        return rf2.BufferHeader.from_buffer_copy(self._mm, 0)

    def _read_at(self, struct: type[_S], offset: int) -> _S | None:
        """Seqlock-guarded copy of one struct at a fixed offset, or None if the
        writer never settled across `_SEQLOCK_RETRIES` attempts."""
        for attempt in range(_SEQLOCK_RETRIES):
            header = rf2.BufferHeader.from_buffer_copy(self._mm, 0)
            payload = struct.from_buffer_copy(self._mm, offset)
            after = rf2.BufferHeader.from_buffer_copy(self._mm, 0)
            if (
                header.mVersionUpdateBegin == header.mVersionUpdateEnd
                and header.mVersionUpdateBegin == after.mVersionUpdateBegin
            ):
                return payload
            if attempt + 1 < _SEQLOCK_RETRIES:
                time.sleep(_SEQLOCK_BACKOFF)
        return None

    def close(self) -> None:
        self._mm.close()


def _find_by_id(entries: Sequence[rf2.VehicleTelemetry], vehicle_id: int) -> int | None:
    """Index of the entry with this `mID`, or None.

    Split out from the reader so the array-scanning logic is testable without a game,
    the same way `_select_player` is for scoring.
    """
    for i, v in enumerate(entries):
        if v.mID == vehicle_id:
            return i
    return None


class TelemetryReader(_SeqlockReader):
    """Reads `$rFactor2SMMP_Telemetry$`, addressing the player by `mID`.

    The vehicle array is strided with `VEHICLE_TELEMETRY_SIZE` — a measured constant,
    not `sizeof(VehicleTelemetry)`, which is only a prefix view. Which car sits at
    which index is the game's business and changes between sessions (the rig run that
    proved this had the player at 18 of 19), so every read resolves the player from
    the `mID` the scoring buffer reports rather than from a slot number.
    """

    def __init__(self, name: str = rf2.TELEMETRY_MMAP) -> None:
        super().__init__(name, rf2.TELEMETRY_BUFFER_SIZE)
        self._player_index: int | None = None

    @property
    def player_index(self) -> int | None:
        """Array slot the player was last found in. Diagnostic only — nothing reads
        telemetry through it, and it is re-validated on every read."""
        return self._player_index

    def num_vehicles(self) -> int:
        """Cars in the session, from the buffer header. Clamped, because a torn or
        absent header would otherwise send the scan off the end of the mapping."""
        return max(0, min(self.header().mNumVehicles, rf2.MAX_VEHICLES))

    def _vehicle(self, index: int) -> rf2.VehicleTelemetry | None:
        offset = rf2.VEHICLE_ARRAY_OFFSET + index * rf2.VEHICLE_TELEMETRY_SIZE
        return self._read_at(rf2.VehicleTelemetry, offset)

    def vehicle_ids(self) -> list[int]:
        """`mID` of every entry in the array. Used by `probe` to validate the stride:
        if `VEHICLE_TELEMETRY_SIZE` is wrong these come back as garbage that will not
        match the scoring buffer's ids, which is the cheapest way to catch the layout
        drifting after a game update."""
        return [v.mID for i in range(self.num_vehicles()) if (v := self._vehicle(i)) is not None]

    def read(self, player_id: int) -> TelemetrySnapshot | None:
        """Snapshot of the car with `mID == player_id`, or None if unreadable.

        The index is cached and re-validated by `mID` on each read, so the steady
        state costs one struct copy; the full scan only runs when the session
        reshuffles (a car leaves, or the player switches vehicle).
        """
        if self._player_index is not None:
            cached = self._vehicle(self._player_index)
            if cached is not None and cached.mID == player_id:
                return _decode(cached)

        count = self.num_vehicles()
        # Keep the real array index alongside each entry: a torn read can drop an
        # element, so a position in the filtered list is not the index to cache.
        pairs = [(i, v) for i in range(count) if (v := self._vehicle(i)) is not None]
        position = _find_by_id([v for _, v in pairs], player_id)
        if position is None:
            self._player_index = None
            return None
        self._player_index, player = pairs[position]
        return _decode(player)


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
    player_index: int
    """Slot the player was found in. Carried purely so `probe` can show it — with 19
    cars on track it is the single most useful number for telling "we picked the right
    car" from "we picked slot 0 and got an AI"."""

    driver_name: str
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


class ScoringReader(_SeqlockReader):
    """Reads `$rFactor2SMMP_Scoring$`, and decides who the local player is.

    This buffer is authoritative for two things the telemetry buffer cannot answer:
    `mLapDist` (the distance domain the whole pipeline rests on) and which entry is
    the human driver. Its vehicle array strides on `sizeof(VehicleScoring)`, which is
    a full transcription rather than a prefix.
    """

    def __init__(self, name: str = rf2.SCORING_MMAP) -> None:
        super().__init__(name, rf2.SCORING_BUFFER_SIZE)
        self._player_index: int | None = None

    def _vehicle(self, index: int) -> rf2.VehicleScoring | None:
        offset = rf2.SCORING_VEHICLE_ARRAY_OFFSET + index * ctypes.sizeof(rf2.VehicleScoring)
        return self._read_at(rf2.VehicleScoring, offset)

    def num_vehicles(self) -> int:
        """Cars in the session. Unlike telemetry, this count lives inside `ScoringInfo`
        rather than the buffer header — the header's fourth word here is already the
        first bytes of `mTrackName`."""
        info = self._read_at(rf2.ScoringInfo, rf2.SCORING_INFO_OFFSET)
        if info is None:
            return 0
        return max(0, min(info.mNumVehicles, rf2.MAX_VEHICLES))

    def vehicle_ids(self) -> list[int]:
        """`mID` of every entry, for the stride cross-check in `probe`."""
        return [v.mID for i in range(self.num_vehicles()) if (v := self._vehicle(i)) is not None]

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

        found: tuple[int, rf2.VehicleScoring] | None = None
        if self._player_index is not None and self._player_index < count:
            cached = self._vehicle(self._player_index)
            if cached is not None and (cached.mIsPlayer or cached.mControl == 0):
                found = (self._player_index, cached)

        if found is None:
            # Keep the real array index alongside each entry: a torn read can drop an
            # element, so the position in the filtered list is not the array index we
            # must cache and re-read next frame.
            pairs = [(i, v) for i in range(count) if (v := self._vehicle(i)) is not None]
            position = _select_player([v for _, v in pairs])
            if position is None:
                self._player_index = None
                return None
            found = pairs[position]

        index, player = found
        self._player_index = index

        return ScoringSnapshot(
            track_name=info.mTrackName.decode("utf-8", "replace").strip("\x00"),
            track_length=info.mLapDist,
            num_vehicles=count,
            player_id=player.mID,
            player_index=index,
            driver_name=player.mDriverName.decode("utf-8", "replace").strip("\x00"),
            lap_distance=player.mLapDist,
            is_player=bool(player.mIsPlayer),
            control=player.mControl,
        )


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


def _report_writer_state(label: str, reader: _SeqlockReader) -> None:
    """Print whether a buffer exists and is being written to, before any guarded read.

    This exists because "never settled" is ambiguous on its own: it means either the
    plugin is not writing at all, or it is writing and we caught it mid-update. The
    raw counter separates the two — a counter that advances between runs is a live
    writer — and not having that distinction is what cost an on-rig session.
    """
    header = reader.header()
    settled = header.mVersionUpdateBegin == header.mVersionUpdateEnd
    state = "settled" if settled else "mid-update"
    print(f"      {label:<10} update counter {header.mVersionUpdateBegin} ({state})")


def probe() -> int:
    """Validate the struct layout against a running game. Returns a process exit code.

    A wrong offset produces values that are *structurally* fine but physically absurd,
    so this checks physics and identity rather than parse success. Order matters:
    scoring is read first because it names the local player, and only then can the
    right entry be picked out of the telemetry array.
    """
    try:
        scoring_reader = ScoringReader()
    except SharedMemoryUnavailable as exc:
        print(f"FAIL  {exc}")
        return 2
    try:
        telemetry_reader = TelemetryReader()
    except SharedMemoryUnavailable as exc:
        scoring_reader.close()
        print(f"FAIL  {exc}")
        return 2

    try:
        _report_writer_state("telemetry", telemetry_reader)
        _report_writer_state("scoring", scoring_reader)

        scoring = scoring_reader.read()
        if scoring is None:
            print(
                "FAIL  scoring buffer never settled, or no local player is on track. "
                "If the counters above are advancing between runs the plugin is alive — "
                "get a car out of the garage and re-run."
            )
            return 2

        snapshot = telemetry_reader.read(scoring.player_id)
        if snapshot is None:
            print(
                f"FAIL  no telemetry entry with mID={scoring.player_id} "
                f"({scoring.driver_name!r}) among {telemetry_reader.num_vehicles()} cars. "
                "Either the buffer never settled, or VEHICLE_TELEMETRY_SIZE is wrong for "
                "this build and the vehicle array is being strided into garbage."
            )
            return 2

        telemetry_ids = telemetry_reader.vehicle_ids()
        scoring_ids = scoring_reader.vehicle_ids()

        checks = [
            ("throttle in 0..1", 0.0 <= snapshot.throttle <= 1.0, snapshot.throttle),
            ("brake in 0..1", 0.0 <= snapshot.brake <= 1.0, snapshot.brake),
            ("steering in -1..1", -1.0 <= snapshot.steering <= 1.0, snapshot.steering),
            ("speed under 150 m/s", 0.0 <= snapshot.speed < 150.0, snapshot.speed),
            ("gear in -1..9", -1 <= snapshot.gear <= 9, snapshot.gear),
            ("rpm under 20000", 0.0 <= snapshot.rpm < 20000.0, snapshot.rpm),
            # Corner detection rests entirely on this one field: `corners.py` segments
            # a lap by curvature (a_lat / v^2) and nothing else. Read it wrong and no
            # corner is ever found, so no metric is computed and no tip can fire — an
            # overlay that runs all session and says nothing, with every other check
            # here passing. 60 m/s^2 is ~6g, beyond any road car on any circuit.
            (
                "lateral accel under 60 m/s²",
                abs(snapshot.local_accel_x) < 60.0,
                snapshot.local_accel_x,
            ),
            ("track name is text", snapshot.track_name.isprintable(), snapshot.track_name),
            ("car name is text", snapshot.vehicle_name.isprintable(), snapshot.vehicle_name),
            (
                "track length 200m..30km",
                _MIN_TRACK_LENGTH <= scoring.track_length <= 30_000.0,
                scoring.track_length,
            ),
            # Negative on purpose at the bottom end: `mLapDist` is measured from the
            # timing line, so a car on the grid or leaving the pits sits *behind* it and
            # reports a small negative. Requiring >= 0 made this fail on a correctly
            # decoded stationary car and print "the struct layout does not match this
            # build" — a diagnostic that lies is worse than none, because the next time
            # the layout really does shift nobody will believe it.
            (
                "lap dist within track",
                -_LAP_DIST_BEHIND_LINE * scoring.track_length
                <= scoring.lap_distance
                <= scoring.track_length + 10.0,
                scoring.lap_distance,
            ),
            ("num vehicles >= 1", scoring.num_vehicles >= 1, scoring.num_vehicles),
            ("driver is human", scoring.is_player or scoring.control == 0, scoring.driver_name),
            # The stride cross-check. Both arrays hold the same cars, so their id sets
            # must match; if VEHICLE_TELEMETRY_SIZE drifts, the telemetry side decays
            # into duplicates and nonsense while every individual field still "parses".
            ("vehicle ids unique", len(set(telemetry_ids)) == len(telemetry_ids), telemetry_ids),
            (
                "telemetry ids == scoring ids",
                sorted(telemetry_ids) == sorted(scoring_ids),
                (len(telemetry_ids), len(scoring_ids)),
            ),
        ]

        print(
            f"\n      player     {scoring.driver_name!r} in {snapshot.vehicle_name!r} — "
            f"scoring slot {scoring.player_index}, telemetry slot "
            f"{telemetry_reader.player_index}, of {scoring.num_vehicles} cars\n"
        )

        failed = 0
        for label, ok, value in checks:
            print(f"{'ok  ' if ok else 'FAIL'}  {label:<28} {value!r}")
            failed += not ok

        if failed:
            print(
                f"\n{failed} check(s) failed. The struct layout in rf2_structs.py does not "
                "match this build of LMU — re-derive the offsets before using live telemetry."
            )
            return 1
        print(
            "\nLayout looks correct. Drive a lap and re-run to confirm values track your "
            "inputs, and that lap distance climbs then wraps to ~0 at the line.\n"
            "Re-run once mid-corner too: this is a single snapshot, so it can only bound "
            "lateral accel, not prove it moves — and a field stuck at zero would silently "
            "cost you every corner."
        )
        return 0
    finally:
        telemetry_reader.close()
        scoring_reader.close()


class SharedMemorySource:
    """The live source: telemetry inputs fused with the scoring buffer's lap distance.

    Construction is where the assumptions are checked, so a misconfigured rig fails
    immediately with an explanation rather than producing a silently wrong lap:

    - both mappings must already exist (not be created by our own open) and settle,
    - a local player must be present, identified from scoring rather than assumed,
    - that player must be findable in the telemetry array by `mID`, since the pedals
      come from telemetry and the lap distance from scoring — reading a slot instead
      would coach one car's inputs against another car's position,
    - the track length must be plausible, which also rejects the zero-filled mapping
      Windows hands back when the plugin is not running.
    """

    def __init__(self) -> None:
        self._scoring = ScoringReader()
        try:
            self._telemetry = TelemetryReader()
        except BaseException:
            self._scoring.close()
            raise
        self._closed = False
        self._released = False

        # Scoring first: it is what decides who the player is. Only with an mID in
        # hand is there a defensible way to pick an entry out of the telemetry array.
        scoring = self._scoring.read()
        if scoring is None:
            self.close()
            raise SharedMemoryUnavailable(
                "The scoring buffer is open but not settling, or has no local player on "
                "track. Start a session and get the car out of the garage, then try again. "
                "`race-master probe` reports which buffer is at fault."
            )
        if scoring.track_length < _MIN_TRACK_LENGTH:
            self.close()
            raise SharedMemoryUnavailable(
                f"Scoring reports a track length of {scoring.track_length:.0f} m, which is "
                "not a live session. Is LMU running with a car on track?"
            )

        tel = self._telemetry.read(scoring.player_id)
        if tel is None:
            self.close()
            raise SharedMemoryUnavailable(
                f"The local player is {scoring.driver_name!r} (mID={scoring.player_id}), but "
                "no telemetry entry with that mID could be read. Either the buffer is not "
                "settling, or VEHICLE_TELEMETRY_SIZE does not match this build of LMU and "
                "the vehicle array is being strided wrongly — run `race-master probe`."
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
        try:
            yield from self._frames()
        finally:
            # The mappings are released here, on the thread that has been reading them.
            # `stop()` may be called from another thread and deliberately leaves them
            # alone, because unmapping under an in-flight `from_buffer_copy` raises.
            self._release()

    def _frames(self) -> Iterator[TelemetryFrame]:
        last_et = -1.0
        failures = 0
        while not self._closed:
            tel = self._telemetry.read(self._player_id)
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

    def stop(self) -> None:
        """Ask iteration to end. Callable from another thread; releases nothing.

        The loop above spends almost all its time asleep waiting for the game's next
        physics tick, and returns to the consumer only when one arrives. A paused game,
        or one dropped back to the monitor, never sends another — so a consumer that
        can only bail out *between* frames never gets the chance. That is not
        hypothetical: it is what stranded a real recording's final flush, and only the
        periodic checkpoints in `RecordingSource` saved the laps already driven.
        """
        self._closed = True

    def _release(self) -> None:
        if self._released:
            return
        self._released = True
        self._telemetry.close()
        self._scoring.close()

    def close(self) -> None:
        self.stop()
        self._release()
