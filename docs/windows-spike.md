# The Windows spike

Do this before writing any more analysis code. Everything downstream is built and
tested, but it is all fed by generated laps. Until real telemetry flows, none of it
is proven against the game — and if LMU turns out not to expose what we need, the
shape of `TelemetryFrame` is what changes.

**Status (2026-07-25): steps 1–3 are done.** The layout was verified against a live
19-car session at Spa; see "What the rig run established" below for what that pinned
down and what it did not. Step 4 — recording real laps — is now the open task.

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

This is the step that matters. A wrong offset does not raise — it returns numbers
that look plausible and are wrong, which would poison every metric and every piece of
coaching downstream. The probe checks physics and identity rather than parse success:
pedals within 0..1, speed in a sane range, name fields that are actually text, lap
distance inside the track length, and the two buffers agreeing on which cars exist.

Re-run it after every LMU update. It takes seconds and it is the only thing standing
between a shifted struct and a lap of confidently wrong coaching.

If it fails, re-derive the offsets from the plugin's headers before going further.

## 3. Get `lap_distance` — done

`mLapDist` lives in the **scoring** buffer (`$rFactor2SMMP_Scoring$`), not the
telemetry buffer.

- `rF2ScoringInfo` and `rF2VehicleScoringInfo` are transcribed in full in
  `rf2_structs.py` (as `ScoringInfo` / `VehicleScoring`), so the vehicle array is
  strideable and `mLapDist` is read directly.
- `SharedMemorySource` fuses that with the telemetry inputs, and `probe`
  sanity-checks lap distance and track length as well as the telemetry physics.
- The **player index** question is resolved properly: the local player is identified
  from the scoring buffer (`mIsPlayer` / `mControl`), and the *telemetry* array is
  strided by `VEHICLE_TELEMETRY_SIZE` and matched on `mID`. No slot is assumed on
  either side.

The alternative, not taken: **LMU's local REST API.** LMU exposes an HTTP endpoint
on localhost that community fuel and setup tools use, but polling HTTP per frame
would not meet the frame budget, so shared memory is the path.

## What the rig run established (2026-07-25)

A live 19-car practice session at Spa-Francorchamps, LMU running as PID 21592.

Confirmed:

- `SCORING_INFO_OFFSET = 12` — `mTrackName` there reads
  "Circuit de Spa-Francorchamps"; track length 6981.6 m.
- `VEHICLE_ARRAY_OFFSET = 16`, scoring stride 584, telemetry stride **1888**. All 19
  entries in both arrays decoded to real driver names, car names, lap distances and
  sane pedal/gear/RPM values.
- Field offsets within the telemetry prefix — `mTrackName` landed at +96, as
  transcribed.

Three things went wrong first, and each left a mark on the code:

1. **`probe` reported "buffer never settled" while the game was running fine.** The
   telemetry counter was advancing at ~50Hz with `mVersionUpdateBegin` one ahead of
   `mVersionUpdateEnd` — the writer parked mid-update. Eight retries with no yield all
   land inside the same microsecond window, so every attempt saw the same torn state.
   Retries now sleep `_SEQLOCK_BACKOFF` between attempts; the same buffer then settled
   on 300 of 300 reads.
2. **Opening the mapping proved nothing.** `mmap.mmap(-1, size, tagname=...)` *creates*
   a section when the name is absent rather than failing, so "the open succeeded" was
   never evidence the plugin was writing. `OpenFileMapping` is now called first, so a
   missing plugin is an error instead of a silent buffer of zeros. Reach for this
   first when diagnosing: it splits "plugin not writing" from "we are reading the
   wrong offsets", which is otherwise the ambiguity that eats the session.
3. **The player was at index 18, not 0.** Telemetry slot 0 held an AI car ("Garage
   59", `mID=1`). Slot 0 is not a fallback worth having — in any race it is wrong.

Still open: these offsets are confirmed for one build of LMU on one date.

**`lateral_accel`'s sign is now settled** (2026-07-25, first real recording). Segmenting
a recorded Spa lap produced a map that matches the circuit: La Source right, Pouhon and
Blanchimont left, Bus Stop last. `corners.py` calls positive curvature a left corner, so
that map is only correct if positive a_lat is a left turn — which is what
`shared_memory._frame_from` assumed and `synthetic.py` emits. The odd one out was
`frame.py`'s docstring, which claimed the opposite and has been corrected. No code moved.

That segmentation is also the cheapest end-to-end check available: a recording whose
corner map does not look like the circuit means the pipeline is wrong somewhere above
it, and `race-master analyse <file>` prints the map in a couple of seconds.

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
