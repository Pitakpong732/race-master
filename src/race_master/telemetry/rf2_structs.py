"""ctypes views over the rF2 Shared Memory Map Plugin buffers.

Le Mans Ultimate is built on the rFactor 2 engine and exposes the same internals
plugin interface, so the community `rF2 Shared Memory Map Plugin` (The Iron Wolf)
is the access path. The user must install it into LMU's `Plugins/` directory.

A wrong offset here does not crash — it silently yields plausible-looking garbage,
which would poison every number downstream. Three levels of verification apply, and
as of 2026-07-25 all three have been done:

1. Field order, types and sizes were cross-checked against LMU's own shipped SDK
   header, `Support/SharedMemoryInterface/InternalsPlugin.hpp`, which is
   `#pragma pack(4)` — matching `_pack_ = 4` here. `TelemInfoV01`, `ScoringInfoV01`
   and `VehicleScoringInfoV01` there agree field-for-field with the structs below for
   every field this code reads. (Their *tails* have been repurposed into named fields
   in newer builds — e.g. `mSteamID`/`mVehFilename` where classic rF2 had padding —
   but the overall struct sizes are preserved, so the strides still hold.)
2. Struct sizes and derived offsets are asserted in `tests/test_shared_memory.py`, so
   a retyped or reordered field trips a test rather than reaching the game.
3. VERIFIED ON-RIG against a running copy of LMU (2026-07-25, Spa-Francorchamps,
   19-car session). Both buffers were strided end-to-end and every entry decoded
   correctly: driver names, vehicle names, lap distance, throttle, brake, gear and
   RPM were all sane for all 19 cars, `ScoringInfo.mTrackName` read
   "Circuit de Spa-Francorchamps" at `SCORING_INFO_OFFSET`, and track length came
   back as 6981.6 m. The telemetry element stride was *measured* (see
   `VEHICLE_TELEMETRY_SIZE`) rather than inferred.

What is still not pinned down is other LMU builds: these offsets are confirmed for
the build current on that date only. `race-master probe` re-checks them in a few
seconds and should be re-run after a game update.
"""

from __future__ import annotations

import ctypes

TELEMETRY_MMAP = "$rFactor2SMMP_Telemetry$"
SCORING_MMAP = "$rFactor2SMMP_Scoring$"

MAX_VEHICLES = 128


class Vec3(ctypes.Structure):
    _pack_ = 4
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double), ("z", ctypes.c_double)]


class BufferHeader(ctypes.Structure):
    """Common prefix of every SMMP buffer.

    `mVersionUpdateBegin` / `mVersionUpdateEnd` implement a seqlock: the writer
    bumps begin, writes, then bumps end. A reader must re-read if they differ or
    if either changed during the read, otherwise it can observe a torn frame —
    which at 60Hz will happen regularly.
    """

    _pack_ = 4
    _fields_ = [
        ("mVersionUpdateBegin", ctypes.c_uint),
        ("mVersionUpdateEnd", ctypes.c_uint),
        ("mBytesUpdatedHint", ctypes.c_int),
        ("mNumVehicles", ctypes.c_int),
    ]


class VehicleTelemetry(ctypes.Structure):
    """Prefix of rF2VehicleTelemetry, up to the driver inputs.

    Truncated on purpose: reading a prefix is safe as long as the prefix layout is
    right, and it keeps the surface that needs verifying small. Extend it when a
    later field (tyre temps, ride height) is actually needed. Everything past the
    driver inputs is wheel/tyre data this coach does not read.

    Truncation costs nothing now that `VEHICLE_TELEMETRY_SIZE` gives the true element
    stride: the array is addressable without transcribing the ~1.4 KB of wheel structs
    that make up the rest of each entry. On-rig confirmation that this prefix is right:
    `mTrackName` landed at +96, exactly where the field order below puts it.
    """

    _pack_ = 4
    _fields_ = [
        ("mID", ctypes.c_int),
        ("mDeltaTime", ctypes.c_double),
        ("mElapsedTime", ctypes.c_double),
        ("mLapNumber", ctypes.c_int),
        ("mLapStartET", ctypes.c_double),
        ("mVehicleName", ctypes.c_char * 64),
        ("mTrackName", ctypes.c_char * 64),
        ("mPos", Vec3),
        ("mLocalVel", Vec3),
        ("mLocalAccel", Vec3),
        ("mOri", Vec3 * 3),
        ("mLocalRot", Vec3),
        ("mLocalRotAccel", Vec3),
        ("mGear", ctypes.c_int),
        ("mEngineRPM", ctypes.c_double),
        ("mEngineWaterTemp", ctypes.c_double),
        ("mEngineOilTemp", ctypes.c_double),
        ("mClutchRPM", ctypes.c_double),
        ("mUnfilteredThrottle", ctypes.c_double),
        ("mUnfilteredBrake", ctypes.c_double),
        ("mUnfilteredSteering", ctypes.c_double),
        ("mUnfilteredClutch", ctypes.c_double),
    ]


VEHICLE_ARRAY_OFFSET = ctypes.sizeof(BufferHeader)
"""Byte offset of `mVehicles[0]` within the telemetry buffer."""

VEHICLE_TELEMETRY_SIZE = 1888
"""Byte stride between entries in the telemetry vehicle array.

This is `sizeof(rF2VehicleTelemetry)`, NOT `sizeof(VehicleTelemetry)` above — the
struct here is a deliberately truncated prefix, so its own size says nothing about
where the next element starts.

MEASURED on the sim rig (2026-07-25) rather than transcribed: the value was recovered
from a live 19-car session by locating successive `mID`/`mTrackName` fields in the raw
buffer, then confirmed by striding all 19 entries and checking every one decoded to
sane physics and real driver names.

This is what makes the player addressable at all. That session put the local player
at **index 18**, with an AI car ("Garage 59") at index 0 — so the earlier assumption
that the player sits at slot 0 is not merely fragile, it is wrong in any normal race.
`SharedMemorySource` now strides this array and matches on `mID` against the scoring
buffer's player entry.
"""

TELEMETRY_BUFFER_SIZE = VEHICLE_ARRAY_OFFSET + MAX_VEHICLES * VEHICLE_TELEMETRY_SIZE
"""Full size of `$rFactor2SMMP_Telemetry$`: the plugin always allocates the whole
`MAX_VEHICLES` array regardless of how many cars are in the session."""


# --------------------------------------------------------------------------- #
# The scoring buffer: $rFactor2SMMP_Scoring$
#
# `mLapDist` — the distance-along-track that the entire analysis pipeline rests on —
# lives here, per vehicle, NOT in the telemetry buffer. So does the authoritative
# "which entry is the local player" flag. Both structs below are transcribed in full
# (not truncated like VehicleTelemetry) because we must stride the vehicle array to
# find the player, which needs the real element size.
#
# Both offsets below were confirmed on-rig: `SCORING_INFO_OFFSET = 12` put
# `mTrackName` on "Circuit de Spa-Francorchamps", and the 584-byte stride walked all
# 19 vehicles with correct names and lap distances.
#
# NOTE ON `long`: the plugin is built with MSVC on Win64 (LLP64), where `long` is
# 4 bytes. Every `long` field below is therefore `c_int`, not `c_long` (which is 8
# bytes on the Linux/macOS boxes where the tests run — using it would silently
# corrupt the layout off-Windows and defeat the point of a cross-platform test).
# --------------------------------------------------------------------------- #


class ScoringInfo(ctypes.Structure):
    """Session-wide scoring context (rF2ScoringInfo). Its `mLapDist` is track length.

    Transcribed in full so `sizeof` yields the true offset to the vehicle array that
    follows it in the buffer. Most fields are unused here but must be present for the
    stride to be correct.
    """

    _pack_ = 4
    _fields_ = [
        ("mTrackName", ctypes.c_char * 64),
        ("mSession", ctypes.c_int),
        ("mCurrentET", ctypes.c_double),
        ("mEndET", ctypes.c_double),
        ("mMaxLaps", ctypes.c_int),
        ("mLapDist", ctypes.c_double),  # distance around the track = track length
        ("_mResultsStream", ctypes.c_ubyte * 8),  # was char* — pointer, never valid here
        ("mNumVehicles", ctypes.c_int),
        ("mGamePhase", ctypes.c_ubyte),
        ("mYellowFlagState", ctypes.c_byte),
        ("mSectorFlag", ctypes.c_byte * 3),
        ("mStartLight", ctypes.c_ubyte),
        ("mNumRedLights", ctypes.c_ubyte),
        ("mInRealtime", ctypes.c_bool),
        ("mPlayerName", ctypes.c_char * 32),
        ("mPlrFileName", ctypes.c_char * 64),
        ("mDarkCloud", ctypes.c_double),
        ("mRaining", ctypes.c_double),
        ("mAmbientTemp", ctypes.c_double),
        ("mTrackTemp", ctypes.c_double),
        ("mWind", Vec3),
        ("mMinPathWetness", ctypes.c_double),
        ("mMaxPathWetness", ctypes.c_double),
        ("mGameMode", ctypes.c_ubyte),
        ("mIsPasswordProtected", ctypes.c_bool),
        ("mServerPort", ctypes.c_ushort),
        ("mServerPublicIP", ctypes.c_uint),
        ("mMaxPlayers", ctypes.c_int),
        ("mServerName", ctypes.c_char * 32),
        ("mStartET", ctypes.c_float),
        ("mAvgPathWetness", ctypes.c_double),
        ("mExpansion", ctypes.c_ubyte * 200),
        ("_mVehicle", ctypes.c_ubyte * 8),  # was rF2VehicleScoringInfo* — pointer
    ]


class VehicleScoring(ctypes.Structure):
    """Per-vehicle scoring entry (rF2VehicleScoringInfo).

    `mLapDist` is the field the pipeline needs; `mIsPlayer` / `mControl` identify the
    local driver; `mID` cross-checks against the telemetry buffer. Transcribed in
    full so the array can be strided — the fields after `mLapDist` are what determine
    where the *next* element starts.
    """

    _pack_ = 4
    _fields_ = [
        ("mID", ctypes.c_int),
        ("mDriverName", ctypes.c_char * 32),
        ("mVehicleName", ctypes.c_char * 64),
        ("mTotalLaps", ctypes.c_short),
        ("mSector", ctypes.c_byte),
        ("mFinishStatus", ctypes.c_byte),
        ("mLapDist", ctypes.c_double),  # current distance around track (metres)
        ("mPathLateral", ctypes.c_double),
        ("mTrackEdge", ctypes.c_double),
        ("mBestSector1", ctypes.c_double),
        ("mBestSector2", ctypes.c_double),
        ("mBestLapTime", ctypes.c_double),
        ("mLastSector1", ctypes.c_double),
        ("mLastSector2", ctypes.c_double),
        ("mLastLapTime", ctypes.c_double),
        ("mCurSector1", ctypes.c_double),
        ("mCurSector2", ctypes.c_double),
        ("mNumPitstops", ctypes.c_short),
        ("mNumPenalties", ctypes.c_short),
        ("mIsPlayer", ctypes.c_bool),
        ("mControl", ctypes.c_byte),  # 0 = local player, 1 = local AI, 2 = remote, 3 = replay
        ("mInPits", ctypes.c_bool),
        ("mPlace", ctypes.c_ubyte),
        ("mVehicleClass", ctypes.c_char * 32),
        ("mTimeBehindNext", ctypes.c_double),
        ("mLapsBehindNext", ctypes.c_int),
        ("mTimeBehindLeader", ctypes.c_double),
        ("mLapsBehindLeader", ctypes.c_int),
        ("mLapStartET", ctypes.c_double),
        ("mPos", Vec3),
        ("mLocalVel", Vec3),
        ("mLocalAccel", Vec3),
        ("mOri", Vec3 * 3),
        ("mLocalRot", Vec3),
        ("mLocalRotAccel", Vec3),
        ("mHeadlights", ctypes.c_ubyte),
        ("mPitState", ctypes.c_ubyte),
        ("mServerScored", ctypes.c_ubyte),
        ("mIndividualPhase", ctypes.c_ubyte),
        ("mQualification", ctypes.c_int),
        ("mTimeIntoLap", ctypes.c_double),
        ("mEstimatedLapTime", ctypes.c_double),
        ("mPitGroup", ctypes.c_char * 24),
        ("mFlag", ctypes.c_ubyte),
        ("mUnderYellow", ctypes.c_bool),
        ("mCountLapFlag", ctypes.c_ubyte),
        ("mInGarageStall", ctypes.c_bool),
        ("mUpgradePack", ctypes.c_ubyte * 16),
        ("mPitLapDist", ctypes.c_float),
        ("mBestLapSector1", ctypes.c_float),
        ("mBestLapSector2", ctypes.c_float),
        ("mExpansion", ctypes.c_ubyte * 48),
    ]


# The scoring buffer shares the seqlock prefix (mVersionUpdateBegin/End) but, unlike
# telemetry, has NO mNumVehicles in the header — that count lives inside ScoringInfo.
# So the info block starts after begin/end/mBytesUpdatedHint (three 4-byte fields),
# not after the full 16-byte BufferHeader.
SCORING_INFO_OFFSET = 12
SCORING_VEHICLE_ARRAY_OFFSET = SCORING_INFO_OFFSET + ctypes.sizeof(ScoringInfo)

# Documented plugin sizes, asserted in tests. If pack/field transcription drifts,
# these change and the guard fails before a wrong offset ever reaches the game.
SCORING_INFO_SIZE = 548
VEHICLE_SCORING_SIZE = 584

SCORING_BUFFER_SIZE = SCORING_VEHICLE_ARRAY_OFFSET + MAX_VEHICLES * VEHICLE_SCORING_SIZE
