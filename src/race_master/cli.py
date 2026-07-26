"""Command line entry points.

`demo` and `analyse` exist so that the entire pipeline below `telemetry/` can be
exercised on any machine, with no game and no Windows. That is not a convenience —
it is what makes this project developable at all, since the sim rig is not where you
want to be running a test suite.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from race_master.analysis.reference import ReferenceLap, ReferenceStore
from race_master.core.lap import laps_from
from race_master.engine import CoachEngine
from race_master.telemetry.frame import SessionInfo
from race_master.telemetry.reckon import ReckonedDistance
from race_master.telemetry.session_file import RecordingSource, ReplaySource, default_path
from race_master.telemetry.source import TelemetrySource
from race_master.telemetry.synthetic import DriverModel, SyntheticSource

DEFAULT_REFERENCE_DIR = Path.home() / ".race-master" / "references"


def _headless(source: TelemetrySource, engine: CoachEngine) -> int:
    """Run the pipeline and print per-lap coaching. No Qt, no window."""
    session = source.session
    print(f"{session.track_name} / {session.vehicle_name} / {session.track_length:.0f} m\n")

    lap = 0
    for frame in source:
        state = engine.push(frame)
        if state.lap_number == lap:
            continue
        lap = state.lap_number
        if not state.lap_counted:
            # `last_lap_time` still holds the previous lap's, so printing it here
            # would report a 21-minute stop in the pits as a 2:26.
            print(f"lap {lap - 1}  not counted")
            continue
        if state.last_lap_time is None:
            continue
        print(f"lap {lap - 1}  {state.last_lap_time:6.2f}s")
        for tip in state.tips:
            # Technique tips have no seconds and none is invented for them, so they are
            # labelled by kind. A zero here would read as "this costs nothing".
            cost = f"-{tip.time_lost:.2f}s" if tip.time_lost is not None else "  เทคนิค"
            print(f"   {cost}  {tip.message}")
        if not state.tips and state.status is not None:
            # Same explanation the overlay shows, from the same field — two wordings
            # of "nothing to say yet" would drift apart the first time one changed.
            print(f"   ({state.status})")
    return 0


def _graphical(source: TelemetrySource, engine: CoachEngine, realtime: bool) -> int:
    try:
        from race_master.overlay.app import run
    except ImportError:
        print(
            "The overlay needs PySide6. Install it with:  uv sync --extra overlay", file=sys.stderr
        )
        return 2
    return run(source, engine, realtime=realtime)


def _demo_reference() -> ReferenceLap:
    """A lap flown at the car's limit, used as the demo's reference.

    Without this the demo would compare the simulated driver against their own best,
    and their consistent mistakes would cancel out — showing no coaching at all,
    which is the opposite of what a demo is for.
    """
    return ReferenceLap.from_lap(laps_from(SyntheticSource(laps=2, jitter=0.0))[0])


def _drive(
    source: TelemetrySource,
    args: argparse.Namespace,
    reference: ReferenceLap | None = None,
) -> int:
    # Outermost, so a recording still holds the game's raw `mLapDist` while everything
    # downstream of here sees distance at the rate the rest of the telemetry arrives.
    source = ReckonedDistance(source)
    session: SessionInfo = source.session
    store = ReferenceStore(args.reference_dir)
    reference = reference or store.load(session.track_name, session.vehicle_name)
    _announce_reference(store, session, reference)

    def remember(new: ReferenceLap) -> None:
        """Persist a new personal best immediately. Never fatal.

        A full disk or a locked file must not end a driving session — the coaching
        still works from memory, and the driver cannot see a traceback from inside
        the car anyway. It is reported so the loss is not silent.
        """
        try:
            store.save(session.track_name, session.vehicle_name, new)
        except OSError as exc:
            print(f"could not save the reference lap: {exc}", file=sys.stderr)

    engine = CoachEngine(session, reference=reference, on_reference=remember)
    if args.headless:
        return _headless(source, engine)
    return _graphical(source, engine, realtime=not args.fast)


def _announce_reference(
    store: ReferenceStore, session: SessionInfo, reference: ReferenceLap | None
) -> None:
    """Say which lap is being coached against, before a wheel is turned.

    A reference the store cannot read is returned as None, which is indistinguishable
    at the call site from having none — and that silence cost a session: a file
    written before `_ARRAYS` grew was discarded, so a Spa run started with no
    reference and the driver got no coaching until their own first flying lap.
    """
    if reference is not None:
        print(f"reference: {reference.lap_time:.3f}s")
    elif store.path(session.track_name, session.vehicle_name).exists():
        print("reference: stored lap is from an older build and cannot be read — driving a new one")
    else:
        print("reference: none yet — the first clean lap becomes it")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="race-master", description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE_DIR)
    parser.add_argument(
        "--headless", action="store_true", help="print coaching instead of drawing it"
    )
    parser.add_argument("--fast", action="store_true", help="do not pace playback to wall clock")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run against a generated lap — no game required")
    demo.add_argument("--laps", type=int, default=6)
    demo.add_argument("--apex-scale", type=float, default=0.97, help="<1 simulates a slower driver")
    demo.add_argument("--coast", type=float, default=15.0, help="metres of post-apex coasting")

    replay = sub.add_parser("replay", help="run against a recorded session")
    replay.add_argument("file", type=Path)

    inspect = sub.add_parser("analyse", help="dump corners, metrics and tips for a recording")
    inspect.add_argument("file", type=Path)
    inspect.add_argument(
        "--metrics",
        action="store_true",
        help="also print the per-corner metric table each rule compares",
    )

    capture = sub.add_parser("record", help="capture a live session to disk")
    capture.add_argument(
        "file",
        type=Path,
        nargs="?",
        help="where to write the session. Omit to name it after the track and the "
        "current time, under sessions/ — which is what a desktop launcher should do, "
        "since reusing a path overwrites the previous recording.",
    )

    sub.add_parser("live", help="run against Le Mans Ultimate (Windows)")
    sub.add_parser("probe", help="verify the shared-memory layout against a running game")

    args = parser.parse_args(argv)

    if args.command == "probe":
        from race_master.telemetry.shared_memory import probe

        return probe()

    if args.command == "analyse":
        from race_master.report import report

        return report(args.file, show_metrics=args.metrics)

    if args.command == "demo":
        driver = DriverModel(apex_scale=args.apex_scale, coast_distance=args.coast, brake=10.0)
        return _drive(SyntheticSource(laps=args.laps, driver=driver), args, _demo_reference())

    if args.command == "replay":
        return _drive(ReplaySource(args.file), args)

    from race_master.telemetry.shared_memory import SharedMemorySource, SharedMemoryUnavailable

    # `live` and `record` both start here, and this is where a misconfigured rig is
    # caught. The exception already explains which buffer failed and points at `probe`;
    # letting it propagate buries that under a traceback. Only this one type is caught —
    # a genuine bug must still raise.
    try:
        source: TelemetrySource = SharedMemorySource()
    except SharedMemoryUnavailable as exc:
        print(f"{exc}", file=sys.stderr)
        return 2

    if args.command == "record":
        # Resolved only now, because the default name uses the track and the track is
        # not known until the game has been read.
        path = args.file or default_path(source.session)
        print(f"recording to {path}", flush=True)
        source = RecordingSource(source, path)
    return _drive(source, args)


if __name__ == "__main__":
    raise SystemExit(main())
