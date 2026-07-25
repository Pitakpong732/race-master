# The Windows spike

Do this before writing any more analysis code. Everything downstream is built and
tested, but it is all fed by generated laps. Until real telemetry flows, none of it
is proven against the game — and if LMU turns out not to expose what we need, the
shape of `TelemetryFrame` is what changes.

## 1. Install the plugin

Install the community **rF2 Shared Memory Map Plugin** (The Iron Wolf) into Le Mans
Ultimate's `Plugins/` directory and enable it.

LMU is built on the rFactor 2 engine and inherits its internals-plugin interface,
but LMU's plugin support has changed across updates. Check which build is current
for your version of the game rather than assuming — this is the single most likely
thing to be out of date.

## 2. Verify the struct layout

```
race-master probe
```

with LMU running and a car on track.

This is the step that matters. `telemetry/rf2_structs.py` transcribes the published
rF2 layout but **has never been checked against a running game by this codebase**. A
wrong offset does not raise — it returns numbers that look plausible and are wrong,
which would poison every metric and every piece of coaching downstream.

The probe checks physics rather than parse success: pedals within 0..1, speed in a
sane range, name fields that are actually text. Drive a lap and re-run it to confirm
the values track your inputs.

If it fails, re-derive the offsets from the plugin's headers before going further.

## 3. Get `lap_distance` — written, needs on-rig confirmation

`mLapDist` lives in the **scoring** buffer (`$rFactor2SMMP_Scoring$`), not the
telemetry buffer. This is now implemented, along option 1 below:

- `rF2ScoringInfo` and `rF2VehicleScoringInfo` are transcribed in full in
  `rf2_structs.py` (as `ScoringInfo` / `VehicleScoring`), so the vehicle array is
  strideable and `mLapDist` is read directly.
- `SharedMemorySource` fuses that with the telemetry inputs, and `probe` now
  sanity-checks lap distance and track length as well as the telemetry physics.
- The **player index** question is resolved: `SharedMemorySource` identifies the
  local player from the scoring buffer (`mIsPlayer` / `mControl`) rather than
  assuming vehicle 0, and refuses to run if the scoring player and telemetry index 0
  are different cars (`mID` mismatch) instead of silently coaching the wrong inputs.

What is **not** done is confirming any of this against a real game — that is step 2
above. In particular, watch that lap distance increases monotonically and wraps to
~0 at the line, and that `lateral_accel`'s sign labels left/right corners correctly
(the mapping in `shared_memory._frame_from` documents which axis was assumed).

The alternative, not taken: **LMU's local REST API.** LMU exposes an HTTP endpoint
on localhost that community fuel and setup tools use, but polling HTTP per frame
would not meet the frame budget, so shared memory is the path.

## 4. Record real sessions

```
race-master record sessions/spa-oreca.npz
```

Then everything works offline again, on any machine:

```
race-master --headless replay sessions/spa-oreca.npz
```

**Record early and record a lot.** Generated laps prove the pipeline runs; only real
laps will show whether the thresholds in `coaching/rules.py` are tuned anywhere near
reality. Expect to retune them — they were set against a physics toy, not a driver.

Commit a couple of short sessions as test fixtures. The generated laps stay useful
alongside them because their mistakes are *known*, which recordings' never quite are.

## 5. Check the overlay composites

Run LMU in **borderless windowed** mode. In exclusive fullscreen the overlay will
simply not be visible; that would need DirectX hooking, which is out of scope.
