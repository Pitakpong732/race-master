# Driving principles, and which of them this code can see

## Why this document exists

Every rule in `coaching/rules.py` compares the driver against **their own best lap**
(`analysis/reference.py`, `BestLapSelector`). That has a ceiling nothing in the code
can see past: a driver who brakes 20 m too early *every* lap has a reference lap that
also brakes 20 m too early, so `evaluate_corner` finds no difference and says nothing.
The system measures **consistency**, not **speed**. Worse, the reference is promoted
every time the driver goes quicker, so the bar rises with the driver's habits and
never points at what the car can actually do.

This document collects the established technique that a coach would use instead, and —
the part that matters for this codebase — pins each principle to a **signal that can
be computed from `TelemetryFrame`**. A principle with no measurable signature is not
something this program can coach; it belongs in the "cannot see" section at the end,
not in a rule.

Sources are listed per principle. Where sources disagree, that is noted rather than
resolved.

---

## 1. The traction circle

A tyre has one grip budget shared between turning and braking/accelerating. Plot
lateral against longitudinal acceleration and the envelope of what the car can do is
roughly an ellipse. Every combination inside it is available; outside it the tyre
slides.

The driver's job is to spend as much of the lap as possible **on the edge** of that
envelope. The classic amateur signature is not going *over* the edge but collapsing
*towards the middle*: full braking in a straight line, then off the brakes entirely,
then turn in. Between "off the brakes" and "at full lateral" the trace dips toward the
origin, and every metre of that dip is grip that was available and went unused.

- Signal: `hypot(a_lat, a_long)` normalised by the measured envelope, per grid point.
- Needs: `longitudinal_accel`, which reaches `TelemetryFrame` but not `Lap`.

Sources: [Virtual Racing School](https://virtualracingschool.com/academy/iracing-career-guide/second-season/the-traction-circle/),
[VR Performance Development](https://vrperfdev.wordpress.com/2016/01/01/traction-circle-g-g-diagram-explained/)

### The envelope is not a circle

Measured from `sessions/spa-manthey.npz` (36,000 frames, Manthey GTE at Spa), taking
only frames above 15 m/s:

| | p50 | p99 | p99.5 | max |
|---|---|---|---|---|
| lateral \|a\| | 0.64 g | 2.03 g | 2.17 g | 2.58 g |
| braking | — | 1.97 g | 2.06 g | 2.31 g |
| acceleration | — | 0.73 g | 0.79 g | 1.18 g |

Braking reaches ~2 g but acceleration stops at ~0.8 g, because accelerating is limited
by engine power, not by tyre grip. A symmetric circle would therefore report that the
driver "never uses the available grip on exit" in every corner on every lap — advice
that cannot be acted on, because the grip it refers to is not reachable.

**The speed filter is not optional.** Without it the same file shows 12 g lateral and
16 g braking. Those all occur below 15 m/s, when the car is being reset or spawned in
the pits — not driving. Above that floor, no frame in the session exceeds 3 g.

**Use a percentile, not the maximum.** The maximum is a single unrepeatable frame.
p99.5 is a limit the driver reached repeatedly, which also makes readings above 100%
meaningful: they are lock-ups and slides, not measurement noise.

### Unused grip is only a mistake if it was reachable

The first version of this rule fired hardest on corners 9 and 10 at Spa, reporting
44–62% grip usage on every lap including the fastest. Both are wrong. The driver was
at **1.00 throttle** through each, and the speed the grip would allow — 77.6 and
74.8 m/s — is higher than the fastest the car was ever seen to go, 69.9 m/s. Those
corners are limited by engine power, not by the tyres, and no amount of commitment
converts the leftover grip into lap time.

Mean throttle through the corner is the gate, because it is measured rather than
inferred and it stays correct when a slipstream or a lighter fuel load changes what
the car can reach. Advice that cannot be acted on is worse than no advice: it is the
fastest way to teach a driver that the overlay is not worth reading.

---

## 2. Trail braking

Brake hardest in a straight line, then **release brake pressure as steering angle
goes on**, so the two overlap instead of happening in sequence. Weight stays on the
front axle through turn-in, where the grip is needed. Driver61 puts the last 10–15%
of brake pressure in a different category from the rest: it is not there to slow the
car but to control pitch.

Releasing the brake fully before turning is the mistake this addresses, and it is
exactly the dip toward the origin described in §1 — the two principles are the same
physics seen from different angles.

**This is corner-dependent, and coaching it universally would be wrong.** Sources are
explicit that trail braking suits slow corners, where it helps the car rotate, and
that fast corners want much less of it. A rule that fires on a flat-out kink is giving
bad advice with confidence.

- Signal: distance over which `brake > BRAKE_ON` while the car is **turned in** —
  `|steering|` above a quarter of that corner's own peak lock, with an absolute floor.
- Not the derivative. "Steering is *increasing*" is the intuitive phrasing and it does
  not survive contact with real data: `diff(|steering|)` is positive at 49% of grid
  points, a coin flip, so the metric came out as half the braking zone no matter how
  the corner was driven. Differentiating a noisy channel amplifies the noise.
- Both gates are needed. A fraction of the corner's own peak is scale-invariant, so a
  trace made entirely of jitter still clears it; the absolute floor (0.02, against a
  least-steered real corner of 0.067) is what makes "barely turned" read as zero.

Sources: [Driver61 — trail braking](https://driver61.com/uni/trail-braking/),
[Driver61 — corner entry](https://driver61.com/uni/corner-entry/),
[Wikipedia](https://en.wikipedia.org/wiki/Trail_braking)

---

## 3. Corners are not equally valuable

Ross Bentley's ordering: a corner leading onto a straight matters most, then a corner
at the end of a straight, then corners that only connect other corners. A tenth found
at the exit onto the longest straight is worth more than a tenth found anywhere else,
because the speed error is carried for the whole straight.

`rules.py` already honours the *outcome* of this by ranking tips on seconds lost
rather than on how large the error looks — time lost on a slow exit onto a long
straight is naturally larger. But it does not know **why**, so it cannot explain the
priority to the driver or weight a marginal call.

- Signal: distance from a corner's exit to the next corner's entry.
- Needs: straight lengths derived from `detect_corners` output. Not computed today.

Source: [Ross Bentley — Performance Driving Illustrated](https://speedsecrets.com/wp-content/uploads/2019/11/Performance-Driving-Illustrated.pdf)

---

## 4. Coasting is wasted distance

Any stretch with neither pedal applied is time spent neither slowing nor speeding up.
Some of it is unavoidable during gearshifts and the transition at the apex; the rest
is hesitation.

- Signal: time with `throttle < COAST_THRESHOLD` and `brake < COAST_THRESHOLD`.
- Needs: nothing. `CornerMetrics.coast_time` exists and `Cause.COASTING` uses it.

Caveat found in real data: at Spa the reference lap coasted **3.2 s** through Eau
Rouge — that is lifting through a flat-out complex, which is a legitimate technique
there, not hesitation. Absolute coast-time thresholds would flag it; the existing
comparison against the reference does not. Keep that in mind before making this rule
absolute.

---

## 5. Steering should be smooth, and used once

An aggressive turn-in shocks the tyres. Repeated corrections mean the car is not doing
what the driver asked, and each correction scrubs speed. Slow corners want a faster
(but still smooth) input and a later apex; fast corners want a slower input and an
earlier apex.

- Signal: standard deviation of steering *rate* — not steering angle, which depends on
  the car's rack and tells you nothing comparable.
- Needs: nothing. `CornerMetrics.steering_corrections` exists.

Real-data check: on a clean lap this came out at 0.85× the reference; on a messy lap,
2.0×. The channel separates the two cases, so the `steering_ratio = 1.5` threshold is
not obviously mis-set.

Source: [Driver61 — corner entry](https://driver61.com/uni/corner-entry/)

---

## What this data cannot see

Do not write rules that depend on these. Nothing in `TelemetryFrame` supports them,
and any tip built on one would be invented:

- **The line actually driven.** There is no lateral track position, so "you turned in
  too early" and "you ran wide" are not observable. `lap_distance` is centreline
  distance; two different lines through a corner produce the same value.
- **Slip angle, and whether the car is under- or oversteering.** Diagnosing *why* a
  corner was slow — front washing out versus rear stepping — needs wheel speeds and
  slip, which are in the plugin's structs but not transcribed in `rf2_structs.py`.
- **Tyre temperature, pressure and wear.** A stint that slows down over ten laps looks
  identical to a driver getting worse. Long runs will mis-tune any threshold that does
  not account for this.
- **Fuel load.** Same problem, opposite sign.
- **Track limits.** A lap gaining time by running wide is indistinguishable from a
  genuinely faster lap, and would happily be promoted to reference.

The first two are the ones worth revisiting, because the plugin does expose the data —
they are a transcription job in `rf2_structs.py`, not a missing capability.

---

## How this maps to the code

| Principle | Signal | Status |
|---|---|---|
| Traction circle (§1) | `hypot(a_lat, a_long)` / envelope | `analysis/grip.py`, `Cause.GRIP_UNUSED` |
| Trail braking (§2) | brake held while turned in | `trail_brake_distance`, `Cause.NO_TRAIL_BRAKE` |
| Corner priority (§3) | length of the following straight | not computed |
| Coasting (§4) | both pedals released | `coast_time`, `Cause.COASTING` |
| Steering smoothness (§5) | std of steering rate | `steering_corrections`, `Cause.ROUGH_STEERING` |

Rules split into two kinds, and the distinction is the reason this file exists.
`TipKind.RELATIVE` compares the driver against their own best lap and answers "were
you worse than usual". `TipKind.TECHNIQUE` compares them against the car and answers
"is there more here you have never taken" — §1 and §2 are of that kind, and they are
the only rules that still say anything on the fastest lap of the session.

Technique tips carry **no seconds**. Converting unused grip into lap time needs a
minimum-lap-time solve over the driven curvature, which this project does not have.
An invented figure would look authoritative and break the rule the coaching layer
rests on: every number in a tip was computed by a rule.

The right-hand column is the point of the table: it separates what can be coached
today from what needs plumbing first, and it is what keeps this file from becoming a
wish list.
