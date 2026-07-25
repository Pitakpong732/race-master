from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from race_master.analysis.grip import (
    MIN_SPEED,
    at_limit_fraction,
    envelope_from,
    grip_usage,
)
from race_master.core.lap import Lap, laps_from
from race_master.telemetry.synthetic import DriverModel, SyntheticSource

G = 9.81


def test_the_envelope_recovers_the_limits_the_lap_was_built_from(fast_laps: list[Lap]):
    # A known-answer test, which recordings can never give us: the synthetic lap is
    # solved from an explicit DriverModel, so the measured envelope has a correct
    # value to be checked against rather than merely a plausible one.
    driver = DriverModel()
    envelope = envelope_from(fast_laps)

    assert envelope is not None
    assert envelope.lateral == pytest.approx(driver.grip * G, rel=0.05)
    assert envelope.braking == pytest.approx(driver.brake, rel=0.05)
    assert envelope.acceleration == pytest.approx(driver.accel, rel=0.05)


def test_a_weaker_driver_measures_a_smaller_envelope():
    # The envelope is a floor on the car, not the car itself: it can only report grip
    # the driver has actually used. A driver who never reaches the limit measures less,
    # and grip usage will flatter them — the honest direction to be wrong in.
    timid = laps_from(SyntheticSource(laps=3, driver=DriverModel(apex_scale=0.8), jitter=0.0))
    bold = laps_from(SyntheticSource(laps=3, jitter=0.0))

    assert envelope_from(timid).lateral < envelope_from(bold).lateral


def test_grip_is_used_in_corners_and_not_on_straights(fast_laps: list[Lap]):
    lap = fast_laps[0]
    envelope = envelope_from(fast_laps)
    assert envelope is not None
    usage = grip_usage(lap, envelope)

    cornering = np.abs(lap.lateral_accel) > 0.5 * envelope.lateral
    # Coasting down a straight at constant speed uses almost nothing in either axis;
    # if usage were high there, the normalisation would be inverted or mis-scaled.
    straight = (np.abs(lap.lateral_accel) < 0.05 * envelope.lateral) & (
        np.abs(lap.longitudinal_accel) < 0.05 * envelope.braking
    )

    assert usage[cornering].mean() > 0.5
    assert usage[straight].max() < 0.2


def test_low_speed_frames_do_not_reach_the_envelope(fast_laps: list[Lap]):
    # Real telemetry carries 16 g spikes while the car is being reset in the pits.
    # They are only excluded by the speed floor, so this pins that the floor is applied.
    lap = fast_laps[0]
    parked = replace(
        lap,
        speed=np.full_like(lap.speed, MIN_SPEED - 1.0),
        lateral_accel=np.full_like(lap.lateral_accel, 500.0),
    )

    assert envelope_from([parked]) is None


def test_too_little_data_yields_no_envelope():
    # Better to say nothing than to divide by a limit derived from a handful of frames.
    assert envelope_from([]) is None


def test_at_limit_fraction_counts_only_the_edge():
    assert at_limit_fraction(np.array([1.0, 0.95, 0.5, 0.0])) == pytest.approx(0.5)
    assert at_limit_fraction(np.array([])) == 0.0
