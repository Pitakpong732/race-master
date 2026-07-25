from __future__ import annotations

from pathlib import Path

import pytest

from race_master.core.lap import laps_from
from race_master.telemetry.session_file import RecordingSource, ReplaySource
from race_master.telemetry.synthetic import SyntheticSource


def test_record_then_replay_is_lossless(tmp_path: Path):
    # Recordings are the project's real fixtures once there is game data, so a
    # round trip has to preserve frames exactly — a lossy one would silently change
    # every downstream number between a live run and its replay.
    path = tmp_path / "session.npz"
    original = list(RecordingSource(SyntheticSource(laps=2, jitter=0.0), path))

    replayed = list(ReplaySource(path))
    assert len(replayed) == len(original)
    assert replayed[0] == original[0]
    assert replayed[-1] == original[-1]


def test_replay_preserves_session_info(tmp_path: Path):
    path = tmp_path / "session.npz"
    source = SyntheticSource(laps=2, jitter=0.0)
    list(RecordingSource(source, path))

    replayed = ReplaySource(path)
    assert replayed.session == source.session


def test_replayed_laps_match_live_laps(tmp_path: Path):
    path = tmp_path / "session.npz"
    source = SyntheticSource(laps=3, jitter=0.0)
    live = laps_from(RecordingSource(source, path))
    replayed = laps_from(ReplaySource(path))

    assert len(live) == len(replayed)
    assert replayed[0].lap_time == pytest.approx(live[0].lap_time, abs=1e-9)
