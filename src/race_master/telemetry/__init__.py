"""Telemetry acquisition.

Only this package knows which platform or game is in play. `shared_memory` is
deliberately NOT re-exported here — importing it pulls in Windows-only mmap
behaviour, and every module below `telemetry/` must stay importable on macOS and
Linux so the analysis core can be developed and tested off the sim rig.
"""

from race_master.telemetry.frame import SessionInfo, TelemetryFrame
from race_master.telemetry.reckon import DistanceReckoner, ReckonedDistance
from race_master.telemetry.session_file import RecordingSource, ReplaySource
from race_master.telemetry.source import TelemetrySource
from race_master.telemetry.synthetic import DriverModel, SyntheticSource

__all__ = [
    "DistanceReckoner",
    "DriverModel",
    "ReckonedDistance",
    "RecordingSource",
    "ReplaySource",
    "SessionInfo",
    "SyntheticSource",
    "TelemetryFrame",
    "TelemetrySource",
]
