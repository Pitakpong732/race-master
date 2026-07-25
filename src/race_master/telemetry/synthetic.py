"""A physics-plausible lap generator.

This exists so the whole pipeline can be developed and tested on a machine with no
Windows and no game running. It is not a simulator — it solves a simple
point-mass optimal speed profile for a track made of straights and constant-radius
corners, which is enough to produce brake points, apexes and throttle traces that
the corner detector and the coaching rules can be tested against.

Crucially it can also generate a *worse* lap from the same track, by degrading the
driver model. That gives us reference/current pairs with known, intentional errors.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np

from race_master.telemetry.frame import SessionInfo, TelemetryFrame

G = 9.81


@dataclass(frozen=True)
class Segment:
    length: float
    radius: float | None = None
    """None means straight."""

    direction: int = 0
    """+1 left, -1 right, 0 on straights."""


@dataclass(frozen=True)
class DriverModel:
    """Point-mass limits, plus the two mistakes we want to be able to inject."""

    grip: float = 1.6
    """Lateral acceleration limit, in g."""

    accel: float = 4.5
    brake: float = 13.0
    v_max: float = 78.0

    apex_scale: float = 1.0
    """<1 means the driver does not reach the car's cornering limit."""

    coast_distance: float = 0.0
    """Metres after the apex spent neither braking nor accelerating."""


# A fictional 3.2km layout: long straight, heavy braking zone, a fast sweeper,
# a slow hairpin, and a medium corner onto the pit straight.
DEFAULT_TRACK: tuple[Segment, ...] = (
    Segment(700.0),
    Segment(180.0, radius=60.0, direction=-1),
    Segment(320.0),
    Segment(260.0, radius=250.0, direction=1),
    Segment(180.0),
    Segment(120.0, radius=28.0, direction=-1),
    Segment(400.0),
    Segment(200.0, radius=110.0, direction=1),
    Segment(640.0),
)


@dataclass(frozen=True)
class LapProfile:
    """A solved lap, sampled on a uniform distance grid."""

    distance: np.ndarray
    time: np.ndarray
    speed: np.ndarray
    throttle: np.ndarray
    brake: np.ndarray
    steering: np.ndarray
    lateral_accel: np.ndarray
    longitudinal_accel: np.ndarray
    track_length: float

    @property
    def lap_time(self) -> float:
        return float(self.time[-1])


def _radius_profile(track: tuple[Segment, ...], spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Expand the segment list into per-metre curvature and turn direction."""
    total = sum(s.length for s in track)
    distance = np.arange(0.0, total, spacing)
    curvature = np.zeros_like(distance)
    direction = np.zeros_like(distance)

    start = 0.0
    for seg in track:
        end = start + seg.length
        mask = (distance >= start) & (distance < end)
        if seg.radius is not None:
            curvature[mask] = 1.0 / seg.radius
            direction[mask] = seg.direction
        start = end
    return curvature, direction


def solve_lap(
    track: tuple[Segment, ...] = DEFAULT_TRACK,
    driver: DriverModel | None = None,
    spacing: float = 1.0,
) -> LapProfile:
    """Solve a speed profile with a backward (braking) then forward (traction) pass.

    The backward pass is what creates realistic brake points: each corner's entry
    speed is limited by how long it takes to decelerate into it. Weakening
    `driver.brake` therefore moves the brake point earlier, exactly like a driver
    who does not trust the car under braking.
    """
    driver = driver or DriverModel()
    curvature, direction = _radius_profile(track, spacing)
    n = len(curvature)
    total = float(n * spacing)

    # Cornering limit: v = sqrt(a_lat / kappa), unbounded on straights.
    with np.errstate(divide="ignore"):
        v_limit = np.where(
            curvature > 0,
            np.sqrt(driver.grip * G / np.maximum(curvature, 1e-9)) * driver.apex_scale,
            driver.v_max,
        )
    v = np.minimum(v_limit, driver.v_max)

    # Backward pass, run twice so the profile wraps across the start/finish line.
    for _ in range(2):
        for i in range(n - 1, -1, -1):
            nxt = v[(i + 1) % n]
            v[i] = min(v[i], math.sqrt(nxt**2 + 2 * driver.brake * spacing))

    # Coasting: neither pedal for a stretch after each apex, so the car decelerates
    # on drag alone. Modelling it as "zero acceleration" instead would hold speed
    # flat, and a flat-speed cell needs *maintenance throttle* to sustain — which is
    # not coasting at all, and would make the coast detector fire on every corner.
    coast_mask = np.zeros(n, dtype=bool)
    if driver.coast_distance > 0:
        corner = curvature > 0
        # An apex is the last cell of each contiguous corner region.
        ends = np.flatnonzero(corner & ~np.roll(corner, -1))
        span = int(driver.coast_distance / spacing)
        for e in ends:
            coast_mask[[(e + k) % n for k in range(span)]] = True

    # Drag, scaled so that full throttle on a straight asymptotes to v_max.
    drag_k = driver.accel / driver.v_max**2

    for _ in range(2):
        for i in range(n):
            nxt = (i + 1) % n
            a = -drag_k * v[i] ** 2 if coast_mask[i] else driver.accel
            reachable = v[i] ** 2 + 2 * a * spacing
            v[nxt] = min(v[nxt], math.sqrt(max(reachable, 1.0)))

    # Derive everything else from the speed profile.
    v_next = np.roll(v, -1)
    long_accel = (v_next**2 - v**2) / (2 * spacing)
    long_accel[-1] = long_accel[-2]

    dt = spacing / np.maximum((v + v_next) / 2, 1.0)
    dt[-1] = dt[-2]
    time = np.concatenate([[0.0], np.cumsum(dt)[:-1]])

    # Pedal positions must overcome drag, not just produce net acceleration: a car
    # holding a constant speed through a corner is on partial throttle, not coasting.
    demand = long_accel + drag_k * v**2
    throttle = np.clip(demand / driver.accel, 0.0, 1.0)
    brake = np.clip(-demand / driver.brake, 0.0, 1.0)
    lateral_accel = v**2 * curvature * direction
    steering = np.clip(curvature * 90.0, 0.0, 1.0) * direction

    return LapProfile(
        distance=np.arange(0.0, total, spacing),
        time=time,
        speed=v,
        throttle=throttle,
        brake=brake,
        steering=steering,
        lateral_accel=lateral_accel,
        longitudinal_accel=long_accel,
        track_length=total,
    )


def _gear(speed: float) -> int:
    return int(np.clip(1 + speed / 11.0, 1, 8))


class SyntheticSource:
    """A `TelemetrySource` that drives the solved profile round and round.

    Each lap is slightly perturbed so consecutive laps are not byte-identical —
    otherwise the coaching rules' consistency filter can never be exercised.
    """

    def __init__(
        self,
        laps: int = 5,
        driver: DriverModel | None = None,
        rate: float = 60.0,
        jitter: float = 0.01,
        seed: int = 0,
    ) -> None:
        self._driver = driver or DriverModel()
        self._laps = laps
        self._rate = rate
        self._jitter = jitter
        self._rng = np.random.default_rng(seed)
        self._profile = solve_lap(driver=self._driver)
        self._session = SessionInfo(
            track_name="Synthetic Circuit",
            vehicle_name="Synthetic LMP2",
            track_length=self._profile.track_length,
        )

    @property
    def session(self) -> SessionInfo:
        return self._session

    def __iter__(self) -> Iterator[TelemetryFrame]:
        elapsed = 0.0
        for lap in range(1, self._laps + 1):
            scale = 1.0 + self._rng.normal(0.0, self._jitter)
            profile = (
                self._profile
                if lap == 1
                else solve_lap(
                    driver=replace(self._driver, apex_scale=self._driver.apex_scale * scale)
                )
            )
            yield from self._lap_frames(profile, lap, elapsed)
            elapsed += profile.lap_time

    def _lap_frames(self, p: LapProfile, lap: int, offset: float) -> Iterator[TelemetryFrame]:
        # Resample the distance-domain profile back into the time domain, which is
        # how a real game hands it to us. Done as whole-array interpolation up front:
        # per-frame np.interp calls made this the slowest part of the test suite.
        t_grid = np.arange(0.0, p.lap_time, 1.0 / self._rate)
        d = np.interp(t_grid, p.time, p.distance)
        columns = {
            name: np.interp(d, p.distance, getattr(p, name))
            for name in (
                "speed",
                "throttle",
                "brake",
                "steering",
                "lateral_accel",
                "longitudinal_accel",
            )
        }
        for i, t in enumerate(t_grid):
            speed = float(columns["speed"][i])
            yield TelemetryFrame(
                elapsed_time=offset + float(t),
                lap_number=lap,
                lap_distance=float(d[i]),
                speed=speed,
                throttle=float(columns["throttle"][i]),
                brake=float(columns["brake"][i]),
                steering=float(columns["steering"][i]),
                gear=_gear(speed),
                rpm=speed * 90.0,
                lateral_accel=float(columns["lateral_accel"][i]),
                longitudinal_accel=float(columns["longitudinal_accel"][i]),
            )

    def stop(self) -> None:
        """No-op: generated frames never block, so the consumer can always bail out."""
        return None

    def close(self) -> None:
        return None
