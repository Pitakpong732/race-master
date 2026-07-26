# The Windows spike

Do this before writing any more analysis code. Everything downstream is built and
tested, but it is all fed by generated laps. Until real telemetry flows, none of it
is proven against the game — and if LMU turns out not to expose what we need, the
shape of `TelemetryFrame` is what changes.

**Status (2026-07-26): all five steps are done.** The layout was verified against a live
19-car session at Spa; see "What the rig run established" below for what that pinned
down and what it did not. Steps 4 and 5 were closed the next day — two Spa sessions
recorded, and the overlay confirmed drawing over the running game.

What is left is not a spike step: the thresholds in `coaching/rules.py` are still the
ones tuned against generated laps. See "What the recordings say" below.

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

## 5. Check the overlay composites — done

Run LMU in **borderless windowed** mode. In exclusive fullscreen the overlay will
simply not be visible; that would need DirectX hooking, which is out of scope.

Confirmed on the rig on 2026-07-26: the overlay draws over the running game.

## What the recordings say (2026-07-26)

Two Spa sessions in the Manthey #91, sixteen complete laps between them (the second
still being driven as this was written), best 2:25.600. The
pipeline reads them end to end — `analyse` finds twelve corners and the map matches
the circuit — so what follows is about the *coaching*, not the plumbing.

**A recording can be analysed while it is still being driven.** `RecordingSource`
checkpoints every `CHECKPOINT_FRAMES` and `write` renames atomically, so
`race-master analyse sessions/<in-progress>.npz` reads a complete file up to the last
checkpoint. This is the fastest feedback loop available for threshold work: drive,
analyse from another window, no need to end the session.

Two things the real laps showed that generated ones could not:

1. **Every lap that reaches the line counted, including the ones that obviously
   should not** — a 4:03 lap through the pits and a 21:42 lap with the car parked on
   track, both graded corner by corner. **Fixed**; see "Lap validity" below.
2. **The volume was wrong, and the ranking under it was worse.** The first flying lap
   after a slow one produced 46 raw tips. `TipTracker` caps what is *shown* at 3, so
   the driver was protected from the volume — but not from what the volume did to the
   ranking. **Fixed**; see "Charging a corner by halves" below.

The thresholds have now had their first pass against real laps — see "Tuning against
a driver's own spread" below. Keep the synthetic tests regardless, because
`test_a_lap_against_itself_produces_nothing` is what catches a threshold tuned too
tight, and only a generated pair has a known-correct answer.

## Charging a corner by halves

Every rule that fired in a corner was handed the corner's total, so five tips read
"-1.79s" for one corner and the ranking beneath them was really rule declaration
order. Two consequences, both visible in the recordings:

- **The cost was counted once per tip.** Four tips for one corner pushed that corner's
  seconds into the ranking four times, and on 4 laps of 10 the top two tips were two
  descriptions of the same corner.
- **The number was often attributed to the wrong place.** On lap 10 the driver was
  *quicker* into corners 3 and 7 than the reference (entry -0.011 s and -0.045 s) and
  lost it all on the exits — yet both corners produced a "your apex was slow" tip
  charging 0.22 s and 0.19 s.

A corner is now split at the reference's slowest point, entry opening at the
reference's brake point rather than at turn-in, and each tip is charged only the half
it describes. Three findings shaped those windows:

- **The braking zone was outside every window.** Both the old `corner_cost` and the
  first version of this split started at turn-in, while a braking mistake costs its
  time before the corner: 0.43–0.59 s per corner on the generated slow lap, charged to
  nothing at all. `BRAKE_EARLY` was being paid seconds it had not caused.
- **`apex_index` is not a usable splitter.** It marks tightest curvature, which lands
  on the corner's first metre in three of twelve corners at Spa and one of four on the
  generated track — a zero-width entry window that silently drops every entry tip.
- **Windows must not overlap.** Opening entry at the brake point can reach back into
  the previous corner's exit, and a second charged to two corners inflates both sides
  of a ranking whose whole job is comparing them.

`root_causes` then keeps one tip per half: the earliest action in the chain that
fired, on the grounds that "carry more speed at the apex" cannot be acted on when the
reason is 40 m of early braking. Over the session: 113 relative tips became 71 root
causes, 66 of them carrying a distinct cost, and the top two tips name the same corner
on 1 lap of 10 instead of 4.

`analyse` marks the difference: `sympt` for a tip suppressed as downstream of another,
`—` for a root cause that has not yet repeated across enough laps. A threshold change
can only ever move the second kind.

## The scoring buffer runs at 5 Hz, and it owns the distance domain

Found while trying to tune tip volume, and it had to be fixed before any of that
tuning could mean anything.

The telemetry buffer advances every physics tick — 50 Hz, measured: median frame
interval 0.020 s, and speed changes on 100% of frames. `mLapDist` comes from the
*scoring* buffer, and that changes on **9.98% of frames, at 0.200 s intervals**. The
source is not at fault; `_frames()` reads scoring on every tick, and the data in it
simply does not move.

What that cost, on a real Spa session:

- 90% of frames landed on a duplicate distance, so `resample` discarded them. The
  distance grid was being fed 5 Hz of the 50 Hz that was recorded.
- The delta curve was a staircase with 0.2 s steps: **18.7% of the track carried a
  jump over 20 ms per metre**, p99 = 180 ms. Per-corner costs came out as multiples
  of ~0.19 s, so ranking tips "by seconds lost" was largely ranking the staircase.
- Brake and throttle points snapped to ~10 m at racing speed — the same size as
  `Thresholds.brake_point_m`. "You braked 17 m early" could be one step of it.

`telemetry/reckon.py` advances the distance by the speed integral between updates and
takes the game's word whenever it arrives, so the reconstruction never drifts for
longer than one 0.2 s interval. After it: 0.7% of the track over 20 ms per metre,
p99 = 15 ms. Against generated laps, where the true distance is known on every frame,
the reconstruction lands within 1 m.

Two decisions inside it are worth keeping:

- **It is causal.** Interpolating between two scoring updates would be more accurate
  and needs the *next* one, which live coaching does not have. Live and offline
  disagreeing about the same lap is a bug this project has already had twice, and it
  is worth more than a slightly better offline number.
- **It is a decorator, applied by `cli._drive` and `report.report`, never by a
  source.** Recordings therefore still hold the game's raw `mLapDist`. Today's
  reconstruction is arithmetic on speed; a better one can only be applied backwards
  to sessions stored as the game reported them.

## Lap validity: a lap the car stopped during is not a lap

A lap through the pit box still covers the whole track and still crosses the line, so
the 90% coverage check passes it. What separates it from a lap is that the car stopped.

Measured over the two recordings, seconds spent under 5 m/s per lap:

| lap | seconds under 5 m/s | what it was |
|---|---|---|
| the 14 clean laps | **0.0** each | 2:25.6 – 2:29.6 |
| 0 | 0.8 | out of the pits |
| 4 | 0.9 | near-stop |
| 8 | 2.2 | reset to pits (also fails coverage) |
| 14 | 6.9 | off |
| 3 | 87.5 | pit stop |
| 9 | 1135.0 | parked |

Nothing overlaps, so `MIN_RACING_SPEED = 5.0` m/s and `MAX_STOPPED_TIME = 0.5` s in
`core/lap.py` sit half a second clear of both sides. The threshold is non-zero only so
that one torn frame reading zero speed cannot discard a lap somebody drove.

Three things worth knowing about it:

- **It is measured on the raw frames, before resampling, and it has to be.** A
  stationary car covers no distance, so the distance grid collapses standing time into
  one cell: the 21:42 lap holds 1135 s of it in the time domain and 0.4 s on the grid.
- **A pit lane driven straight through is not caught**, because the limiter holds the
  car above 5 m/s. Closing that needs `mInPits` from the scoring buffer, which means a
  new `TelemetryFrame` field and a `ReplaySource` that tolerates recordings written
  without it. Deferred deliberately.
- **The grip envelope barely moved**: on the same recording, lateral 2.225 → 2.230 g,
  braking 2.242 → 2.246 g, acceleration 0.756 → 0.743 g. So the bad laps were never
  setting the car's limits — they were diluting the sample around them. It is measured
  from driving only now.

`analyse` prints what it dropped and the number that dropped it, because a rule that
silently deletes five of sixteen laps cannot be tuned:

```
discarded: lap 0 (stopped 0.8s), lap 3 (stopped 87.5s), lap 8 (covered 3848 m), …
```

One thing that surfaced while building this, worth knowing when reading `LapRecorder`:
**LMU increments `lap_number` two or three frames before `lap_distance` wraps.** Both
of the crossing rules therefore fire for a single crossing. The second one is not a
bug and must keep firing — it is what flushes the stale-distance tail of the finished
lap, which would otherwise be flattened by `monotonic` into the start of the next one.
Only its *reporting* is suppressed, by `MIN_LAP_ATTEMPT`.

## Tuning against a driver's own spread

`Thresholds` says it is "tuned to be just above what a driver can reliably reproduce".
That is a measurable claim and nothing had ever measured it. Ten clean laps at Spa,
every metric compared against the same driver's fastest lap, gives the spread of one
driver repeating one circuit in one car:

| metric | p25 | p50 | p75 | p90 | threshold |
|---|---|---|---|---|---|
| \|brake point offset\| m | 2.75 | 5.0 | 11.0 | 18.0 | 10.0 |
| apex speed deficit m/s | — | 0.10 | 1.17 | 2.79 | 1.0 → **1.2** |
| throttle point late m | — | 0.0 | 10.5 | 41.2 | 12.0 |
| coast time extra s | — | 0.0 | 0.35 | 1.09 | 0.15 → **0.35** |
| exit speed deficit m/s | — | 0.17 | 0.80 | 1.79 | 1.0 |
| peak brake ratio | 0.924 | 1.0 | 1.03 | 1.10 | 0.9 |
| steering ratio | — | 1.09 | 1.25 | 1.46 | 1.5 |
| grip used | 0.817 | 0.859 | 0.930 | 0.970 | 0.85 → **0.80** |

Each threshold belongs at that metric's p75, so a tip means "unusual for you" by
construction rather than by assertion. **Most of the values guessed against generated
laps survived**: brake point, throttle point, exit speed, peak brake and steering were
already at or above p75. The two that failed were the two with no driving action
behind them — a floor measured in seconds and a fraction of a traction circle:

- `grip_used` sat at **0.85 against a measured median of 0.859**, so it called half of
  every lap under-driven and fired 4.7 times a lap, more than any other rule. At 0.80
  it fires on the driver's worst quarter.
- `coast_time_s` at 0.15 sat below the median extra coast, reporting a third of all
  corners as coasting.

`min_time_lost` was the loudest of the three, at 0.03 s — well inside the delta's own
noise. The test that settled it: on laps within a second of the reference, where there
is essentially nothing wrong, count the corner-halves clearing the gate.

| min_time_lost | corner-halves on the five cleanest laps |
|---|---|
| 0.10 s | 5, 5, 5, 1, 2 |
| 0.20 s | 1, 2, 2, 1, 0 |

The first is an overlay talking through a clean lap; the second speaks when something
happened. A lap 0.34 s off the driver's best was drawing **eleven** criticisms before
this, and draws one now.

What this did *not* change, and why:

- **`TipTracker` was left alone.** With the thresholds tightened, only 5 tips over 10
  laps reach the driver, and the obvious suspect was the rule that a mistake must
  repeat on *consecutive* laps. The data says otherwise: of the 8 tips that repeat at
  all, 6 do appear on consecutive laps, and the 2 that never do fire on 2 laps of 10.
  Redesigning the tracker would have been fixing a bottleneck that is not there.
- **The quiet is mostly correct.** Five of those eight repeating mistakes are
  TECHNIQUE tips, which is exactly what `docs/driving-principles.md` predicts for a
  consistent driver: comparing someone with their own best lap has little to say when
  they can repeat it, and the car's limits are what is left.

One session, one driver, one car, one track. The numbers are provisional; the method
is the part worth keeping. Re-measure on a second car before trusting any of it.

## The reference lap survives the session

`ReferenceStore` holds the fastest lap ever driven for a (track, car) pair, not the
best of the last session. Two failures on 2026-07-26 are why:

- The stored lap was written before `_ARRAYS` grew a column, so `load` correctly
  refused it — and returned `None`, which is indistinguishable from having no
  reference at all. A Spa session started with no reference and nobody noticed until
  afterwards. `_drive` now prints which of the three cases it is before the car moves.
- A 2:25.600 was driven and lost, because the reference was saved when the process
  exited and the overlay's window was closed instead. `CoachEngine` now reports a new
  personal best on the lap that sets it, the same bargain `CHECKPOINT_FRAMES` makes.

Neither the missing column nor a lost session is recoverable from the store — but
both are recoverable from the *recordings*, and that is the point of keeping them:

```
race-master --headless --fast replay sessions/spa-manthey.npz
```

replays a session at full speed and folds its best lap into the store. Run it over
every recording for a car and the store ends up holding the fastest lap in the
history. That is exactly how the 2:25.600 was recovered.
