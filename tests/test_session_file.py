from __future__ import annotations

from pathlib import Path

import pytest

from race_master.core.lap import laps_from
from race_master.telemetry.frame import SessionInfo
from race_master.telemetry.session_file import (
    DEFAULT_SESSIONS_DIR,
    RecordingSource,
    ReplaySource,
    default_path,
)
from race_master.telemetry.source import TelemetrySource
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


def test_checkpoints_keep_the_whole_session(tmp_path: Path):
    # `.npz` cannot be appended to, so every checkpoint rewrites the file. If a
    # checkpoint dropped the rows it had just written, the finished recording would
    # contain only the frames captured after the last one — a session that looks
    # valid, replays fine, and is missing most of its laps.
    path = tmp_path / "session.npz"
    source = SyntheticSource(laps=3, jitter=0.0)
    original = list(RecordingSource(source, path, checkpoint=50))

    replayed = list(ReplaySource(path))
    assert len(replayed) == len(original)
    assert replayed[0] == original[0]


def test_a_checkpointed_recording_is_readable_mid_session(tmp_path: Path):
    # The point of checkpointing: a session killed before it ends still yields laps.
    path = tmp_path / "session.npz"
    recording = RecordingSource(SyntheticSource(laps=3, jitter=0.0), path, checkpoint=50)

    frames = iter(recording)
    for _ in range(200):
        next(frames)

    # No close(), no flush() — exactly what a hard kill leaves behind.
    assert len(list(ReplaySource(path))) >= 150


def test_the_default_name_says_which_track_and_when():
    # A launcher passes no filename, so this is what every double-clicked session is
    # called. A directory of bare timestamps is useless three weeks later.
    path = default_path(SessionInfo("Circuit de Spa-Francorchamps", "Manthey #91", 6981.6))

    assert path.parent == DEFAULT_SESSIONS_DIR
    assert path.suffix == ".npz"
    assert path.name.startswith("circuit-de-spa-francorchamps-")


def test_different_tracks_get_different_names():
    spa = default_path(SessionInfo("Spa", "car", 7000.0))
    monza = default_path(SessionInfo("Monza", "car", 5800.0))
    assert spa.name != monza.name


def test_a_nameless_track_still_produces_a_usable_path():
    # An empty or punctuation-only track name would otherwise slug to "" and produce a
    # file called "-20260726-0125.npz", or worse a bare directory write.
    path = default_path(SessionInfo("///", "car", 5000.0))
    assert path.name.startswith("session-")


class _StubSource:
    """Records whether it was asked to stop. Stands in for a live, blocking source."""

    def __init__(self, inner: SyntheticSource) -> None:
        self._inner = inner
        self.stopped = False

    @property
    def session(self):
        return self._inner.session

    def __iter__(self):
        return iter(self._inner)

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        return None


def test_stop_reaches_the_wrapped_source_without_writing(tmp_path: Path):
    # `stop` is the one call that crosses threads, so a decorator must pass it down
    # and write nothing: the recording thread may still be appending rows.
    path = tmp_path / "session.npz"
    inner = _StubSource(SyntheticSource(laps=2, jitter=0.0))
    recording = RecordingSource(inner, path)

    recording.stop()

    assert inner.stopped
    assert not path.exists()


def test_every_portable_source_satisfies_the_protocol(tmp_path: Path):
    # A source missing `stop` blocks shutdown forever rather than failing loudly, and
    # only on the rig. `shared_memory` is absent here on purpose — importing it would
    # break the suite everywhere except Windows, which is the whole point of the seam.
    path = tmp_path / "session.npz"
    list(RecordingSource(SyntheticSource(laps=2, jitter=0.0), path))

    for source in (
        SyntheticSource(laps=1),
        ReplaySource(path),
        RecordingSource(SyntheticSource(laps=1), tmp_path / "other.npz"),
    ):
        assert isinstance(source, TelemetrySource)


def test_replayed_laps_match_live_laps(tmp_path: Path):
    path = tmp_path / "session.npz"
    source = SyntheticSource(laps=3, jitter=0.0)
    live = laps_from(RecordingSource(source, path))
    replayed = laps_from(ReplaySource(path))

    assert len(live) == len(replayed)
    assert replayed[0].lap_time == pytest.approx(live[0].lap_time, abs=1e-9)
