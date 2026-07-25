"""Shared fixtures.

The whole suite runs against generated laps rather than recordings, so it works on
any machine with no game installed. Once real LMU sessions are recorded, add them as
`.npz` fixtures alongside these — the generated laps stay useful because their
mistakes are *known*, which recordings' never quite are.

Fixtures are session-scoped: solving a lap profile and simulating 60Hz frames for
several laps is the expensive part of the suite, and none of it is mutated.
"""

from __future__ import annotations

import pytest

from race_master.analysis.reference import ReferenceLap
from race_master.core.lap import Lap, laps_from
from race_master.telemetry.synthetic import DriverModel, SyntheticSource

# Three separate mistakes, all injected at once, so one fixture exercises every rule:
# weaker braking moves the brake point earlier, apex_scale lowers mid-corner speed,
# and coast_distance delays throttle pickup.
SLOW_DRIVER = DriverModel(apex_scale=0.93, brake=9.5, coast_distance=30.0)


@pytest.fixture(scope="session")
def slow_driver() -> DriverModel:
    return SLOW_DRIVER


@pytest.fixture(scope="session")
def fast_laps() -> list[Lap]:
    return laps_from(SyntheticSource(laps=4, jitter=0.0))


@pytest.fixture(scope="session")
def slow_laps() -> list[Lap]:
    return laps_from(SyntheticSource(laps=4, driver=SLOW_DRIVER, jitter=0.0))


@pytest.fixture(scope="session")
def reference(fast_laps: list[Lap]) -> ReferenceLap:
    return ReferenceLap.from_lap(fast_laps[0])
