"""Coaching output.

Messages are Thai, because that is who drives this. They follow one shape:
**corner, error, magnitude, correction**. A tip without a magnitude ("เข้าโค้งเร็วไป")
is not actionable; a tip without a correction is a complaint.

Every number in a message comes from `analysis/`. Nothing here estimates anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

MS_TO_KMH = 3.6


class Cause(StrEnum):
    BRAKE_EARLY = "brake_early"
    BRAKE_LATE = "brake_late"
    UNDER_BRAKING = "under_braking"
    APEX_SLOW = "apex_slow"
    THROTTLE_LATE = "throttle_late"
    COASTING = "coasting"
    EXIT_SLOW = "exit_slow"
    ROUGH_STEERING = "rough_steering"


MESSAGES: dict[Cause, str] = {
    Cause.BRAKE_EARLY: "โค้ง {corner}: เบรกเร็วไป {value:.0f} ม. — เลื่อนจุดเบรกให้ช้าลง",
    Cause.BRAKE_LATE: "โค้ง {corner}: เบรกช้าไป {value:.0f} ม. — เลยจุด apex ทำให้ออกโค้งเสีย",
    Cause.UNDER_BRAKING: "โค้ง {corner}: แรงเบรกสูงสุดแค่ {value:.0f}% ของ reference — กดให้แรงขึ้นช่วงแรก",
    Cause.APEX_SLOW: "โค้ง {corner}: ความเร็วกลางโค้งช้ากว่า {value:.0f} กม./ชม. — ถือความเร็วเข้าโค้งเพิ่ม",
    Cause.THROTTLE_LATE: "โค้ง {corner}: ลงคันเร่งช้าไป {value:.0f} ม. — เปิดคันเร่งเร็วขึ้นหลังพ้น apex",
    Cause.COASTING: "โค้ง {corner}: ปล่อยไหล {value:.2f} วิ — ต่อเบรกกับคันเร่งให้ชิดกัน",
    Cause.EXIT_SLOW: "โค้ง {corner}: ออกโค้งช้ากว่า {value:.0f} กม./ชม. — เสียยาวตลอดทางตรงถัดไป",
    Cause.ROUGH_STEERING: "โค้ง {corner}: พวงมาลัยแกว่ง {value:.1f} เท่าของ reference — หมุนให้นุ่มขึ้น",
}


@dataclass(frozen=True)
class CoachingTip:
    corner_number: int
    cause: Cause
    magnitude: float
    """In the unit the message expects — metres, km/h, seconds, or a ratio."""

    time_lost: float
    """Seconds surrendered in this corner. Used for ranking, shown alongside."""

    @property
    def message(self) -> str:
        return MESSAGES[self.cause].format(corner=self.corner_number, value=self.magnitude)

    @property
    def key(self) -> tuple[int, Cause]:
        return (self.corner_number, self.cause)
