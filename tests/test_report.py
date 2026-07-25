from __future__ import annotations

from pathlib import Path

import pytest

from race_master.report import report
from race_master.telemetry.session_file import RecordingSource, write
from race_master.telemetry.synthetic import DriverModel, SyntheticSource


@pytest.fixture(scope="module")
def recording(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A few laps with injected mistakes, written out the way `record` writes them."""
    path = tmp_path_factory.mktemp("sessions") / "session.npz"
    driver = DriverModel(apex_scale=0.95, brake=10.0, coast_distance=20.0)
    list(RecordingSource(SyntheticSource(laps=5, driver=driver), path))
    return path


def test_a_session_reports_its_track_corners_and_envelope(recording: Path, capsys):
    assert report(recording) == 0

    out = capsys.readouterr().out
    assert "Synthetic Circuit" in out
    assert "corners detected: 4" in out
    # The envelope is what every technique tip is scaled against. If it silently went
    # missing, the tips would vanish with it and the report would still look fine.
    assert "grip envelope: lateral" in out
    assert "at-limit" in out


def test_the_reference_lap_is_still_coached_on_technique(recording: Path, capsys):
    # The whole point of the RELATIVE/TECHNIQUE split: the fastest lap of the session
    # has nothing to compare against, so it is exactly the lap that used to print
    # nothing. If this regresses, absolute coaching has quietly stopped working.
    report(recording)

    out = capsys.readouterr().out
    reference_block = out.split("← reference")[1].split("\nlap ")[0]
    assert "tips:" in reference_block


def test_metrics_mode_prints_a_row_per_corner(recording: Path, capsys):
    assert report(recording, show_metrics=True) == 0

    out = capsys.readouterr().out
    assert "brake_pt m" in out and "grip%" in out and "trail m" in out
    assert "worst: corner" in out


def test_a_recording_with_no_complete_lap_explains_itself(tmp_path: Path, capsys):
    # Half a lap is what you get from a session that was stopped early. It must read as
    # an explanation and an exit code, not a traceback.
    path = tmp_path / "short.npz"
    source = SyntheticSource(laps=1)
    frames = [
        tuple(
            getattr(f, name)
            for name in (
                "elapsed_time",
                "lap_number",
                "lap_distance",
                "speed",
                "throttle",
                "brake",
                "steering",
                "gear",
                "rpm",
                "lateral_accel",
                "longitudinal_accel",
            )
        )
        for f in list(source)[:200]
    ]
    write(path, source.session, frames)

    assert report(path) == 1
    assert "no complete laps" in capsys.readouterr().out
