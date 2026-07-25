# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A real-time driving-coach overlay for **Le Mans Ultimate (LMU)**. It reads live
telemetry, compares the current lap against a reference lap corner-by-corner, and
tells the driver *why* they are losing time.

The differentiator vs. existing tools (TinyPedal, Racelab, Coach Dave Delta) is the
analysis layer: those show a delta number, this explains the cause in plain language.
Coaching messages are Thai; code and docs are English.

## Status

The pipeline is complete and tested from `TelemetryFrame` onwards, and live
acquisition now **works against the real game** — verified 2026-07-25 on a 19-car
session at Spa.

- `telemetry/rf2_structs.py` transcribes both the telemetry *and* scoring layouts.
  Every offset the code reads was confirmed on-rig, and the telemetry element stride
  (`VEHICLE_TELEMETRY_SIZE = 1888`) was *measured* there rather than inferred.
- `SharedMemorySource` fuses telemetry inputs with the scoring buffer's `mLapDist`.
  Both vehicle arrays are strided and the player is matched by `mID` — that rig run
  had the human at telemetry index 18 behind an AI car, so no slot is assumed.

A wrong offset still returns plausible garbage rather than an error, and these are
confirmed for *one build* of LMU. `race-master probe` re-checks the whole layout in
seconds and should be re-run after every game update.

The next task is `record` — real laps, per `docs/windows-spike.md`. Do that before
more analysis work: every threshold in `coaching/rules.py` was tuned against
generated laps, and `lateral_accel`'s sign has still never met an actual corner.

## Commands

```bash
uv sync --extra overlay                        # PySide6 is an optional extra
uv run race-master demo                        # generated lap — no game, any OS
uv run race-master --headless demo             # same coaching as text, no Qt
uv run race-master replay sessions/spa.npz
uv run race-master analyse sessions/spa.npz    # corners, metrics, tips before/after TipTracker
uv run race-master analyse sessions/spa.npz --metrics
uv run race-master record sessions/spa.npz     # Windows
uv run race-master record                      # same, named <track>-<timestamp>.npz
uv run race-master live                        # coach live against LMU (Windows)
uv run race-master probe                       # verify shared-memory layout

uv run pytest
uv run pytest tests/test_corners.py::test_apex_is_the_slowest_point_inside_the_corner
uv run ruff check . && uv run ruff format .
uv run pyright
```

`record.bat` is the double-click launcher for the rig — it runs `record` with no filename
so each session is named after the track and the time, and holds the window open so the
overlay's messages can be read. It must stay CRLF (`.gitattributes` pins this): cmd.exe
mis-parses an LF batch file and dies on the first `rem`.

## Architecture

```
TelemetrySource → LapRecorder → corners/metrics → rules → Overlay
   (60Hz)         (buffers)      (on lap end)     (→tips)   (Qt)
```

`engine.CoachEngine` is the only place these meet. `push()` runs per frame and does
almost nothing; the expensive corner analysis runs once per lap, on the frame that
crosses the line. The overlay receives `RenderState` — plain data, no numpy — so the
Qt layer can be swapped for a web one without touching analysis.

### The distance domain — read this first

**Telemetry arrives in the time domain; all comparison happens in the distance domain.**
At t = 30s two laps are at different points on track, so a sample-by-sample comparison
is meaningless.

`LapRecorder` resamples each completed lap onto a fixed grid of track distance (1m
spacing, from `lap_distance`). Every array on a `Lap` is indexed by metres-along-track,
so element `i` of any two laps refers to the same point on the circuit. Delta is then
`t_current(d) - t_reference(d)`.

Indexing telemetry by sample number anywhere outside `telemetry/` is a bug.

### Corner segmentation

Detected from **curvature** (`a_lat / v²`), not steering angle — steering depends on
the car and setup, curvature is a property of the line.

Detected **once, from the reference lap**, and reused for every comparison lap. Re-detecting
per lap would move segment boundaries whenever the driver took a different line, and
metrics measured over shifting windows cannot be compared.

Known limitation: a corner straddling the start/finish line is split in two.

### Metrics and rules

`analysis/metrics.py` extracts what a coach actually reads — brake point, peak brake,
brake release gradient, min speed and where it happened, throttle-on point, coast time,
steering-rate variance, exit speed. Each is there because it maps to a *correctable
action*; anything added should pass the same test.

`coaching/rules.py` compares against the reference's metrics via explicit thresholds and
ranks tips by **seconds lost**, not by how wrong something looks — braking 30m early
into a hairpin may cost less than a fractionally slow exit onto the longest straight.

### Two kinds of tip, and why

Comparing a driver with their own best lap has a ceiling: a mistake made *every* lap is
in the reference too, so it cancels and is never mentioned. That measures consistency,
not speed. `TipKind.TECHNIQUE` tips fix this by comparing against the car instead —
`analysis/grip.py` measures the traction envelope from the driver's own telemetry, and
grip left unused is true even on the session's fastest lap. `docs/driving-principles.md`
has the sources, the measured numbers, and what this data cannot see.

Technique tips carry `time_lost=None` and must keep doing so. Turning unused grip into
seconds needs a minimum-lap-time solve that does not exist here, and a plausible
invented number would violate the rule below just as surely as an LLM would.

`TipTracker` requires a mistake to repeat across N laps before showing it, and caps
output at 3. Both exist because an overlay that fires on lap-to-lap noise gets ignored
wholesale after about two laps.

### Hard constraint: no LLM arithmetic

If a language model is ever added to phrase tips more naturally, it sits *after*
`coaching/rules.py`, receives finished `CoachingTip` objects, and may only reorder and
rephrase. It runs between laps, never in the frame loop. An LLM computing its own
numbers produces confident, fluent, wrong coaching — worse than silence.

## Platform rules

Runtime is Windows-only (shared memory is Win32), but **everything below `telemetry/`
must stay importable and testable on macOS and Linux** — that is what makes this
developable off the sim rig.

- Never let a Win32 import reach module scope in `core/`, `analysis/`, or `coaching/`.
- `telemetry/__init__.py` deliberately does not re-export `shared_memory`.
- `overlay/` imports PySide6 at module scope, so the CLI imports it lazily and only
  after a graphical mode is chosen. Tests must never reach it.

## Testing

Tests run against `telemetry/synthetic.py`, which solves a point-mass optimal speed
profile over a fictional circuit — backward pass for braking, forward pass for traction.
It can also generate a *worse* lap from the same track by degrading the driver model
(`apex_scale`, `brake`, `coast_distance`), giving reference/current pairs with
**intentional, known** mistakes. That is what makes the coaching rules testable at all.

When real LMU recordings exist, add them as `.npz` fixtures alongside — but keep the
generated laps, because recordings never have known-correct answers.

The load-bearing negative test is `test_a_lap_against_itself_produces_nothing`: if the
reference lap can criticise itself, every threshold is too tight.

## Style notes

- SI units everywhere (m, s, m/s, m/s²). Convert to km/h only in the overlay.
- Analysis is vectorised over numpy arrays, not per-sample Python loops.
- pyright runs in `standard`, not `strict` — numpy's stubs make strict mode report
  thousands of errors about numpy rather than about this codebase.
- Coaching messages state corner, error, magnitude, and correction. A tip without a
  magnitude is not actionable; a tip without a correction is a complaint.
