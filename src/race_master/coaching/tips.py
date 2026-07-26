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


class TipKind(StrEnum):
    """Which question a tip answers. The two are not interchangeable.

    RELATIVE compares the driver against their own best lap, so it catches "this lap
    was worse than you usually are" — and is blind to any mistake made every lap,
    because the reference contains it too.

    TECHNIQUE compares the driver against the car's measured limits. It stays true on
    the fastest lap of the session, which is exactly where RELATIVE has nothing to say.

    They are kept apart in the output because acting on them is different: one means
    "you slipped", the other means "there is more here you have never taken".
    """

    RELATIVE = "relative"
    TECHNIQUE = "technique"


class Cause(StrEnum):
    BRAKE_EARLY = "brake_early"
    BRAKE_LATE = "brake_late"
    UNDER_BRAKING = "under_braking"
    APEX_SLOW = "apex_slow"
    THROTTLE_LATE = "throttle_late"
    COASTING = "coasting"
    EXIT_SLOW = "exit_slow"
    ROUGH_STEERING = "rough_steering"

    GRIP_UNUSED = "grip_unused"
    NO_TRAIL_BRAKE = "no_trail_brake"


TECHNIQUE_CAUSES = frozenset({Cause.GRIP_UNUSED, Cause.NO_TRAIL_BRAKE})
"""Causes measured against the car rather than against another lap. Declared once
here so `rules.py` and the tests agree on the split without restating it."""


MESSAGES: dict[Cause, str] = {
    Cause.BRAKE_EARLY: "โค้ง {corner}: เบรกเร็วไป {value:.0f} ม. — เลื่อนจุดเบรกให้ช้าลง",
    Cause.BRAKE_LATE: "โค้ง {corner}: เบรกช้าไป {value:.0f} ม. — เลยจุด apex ทำให้ออกโค้งเสีย",
    Cause.UNDER_BRAKING: "โค้ง {corner}: แรงเบรกสูงสุดแค่ {value:.0f}% ของ reference — กดให้แรงขึ้นช่วงแรก",
    Cause.APEX_SLOW: "โค้ง {corner}: ความเร็วกลางโค้งช้ากว่า {value:.0f} กม./ชม. — ถือความเร็วเข้าโค้งเพิ่ม",
    Cause.THROTTLE_LATE: "โค้ง {corner}: ลงคันเร่งช้าไป {value:.0f} ม. — เปิดคันเร่งเร็วขึ้นหลังพ้น apex",
    Cause.COASTING: "โค้ง {corner}: ปล่อยไหล {value:.2f} วิ — ต่อเบรกกับคันเร่งให้ชิดกัน",
    Cause.EXIT_SLOW: "โค้ง {corner}: ออกโค้งช้ากว่า {value:.0f} กม./ชม. — เสียยาวตลอดทางตรงถัดไป",
    Cause.ROUGH_STEERING: "โค้ง {corner}: พวงมาลัยแกว่ง {value:.1f} เท่าของ reference — หมุนให้นุ่มขึ้น",
    Cause.GRIP_UNUSED: (
        "โค้ง {corner}: ใช้กริปแค่ {value:.0f}% ของที่รถทำได้ — เข้าโค้งเร็วขึ้นหรือเบรกแรงขึ้นได้อีก"
    ),
    Cause.NO_TRAIL_BRAKE: (
        "โค้ง {corner}: ลากเบรกเข้าโค้งแค่ {value:.0f} ม. — คลายเบรกทีละนิดตอนหมุนพวงมาลัย อย่าถอนหมดก่อนเลี้ยว"
    ),
}


WAITING_FOR_REFERENCE = "กำลังเก็บแลปอ้างอิง — วิ่งให้จบ 1 แลปเต็ม"
LAP_NOT_COUNTED = "แลปที่แล้วไม่นับ (วิ่งไม่ครบรอบ) — เริ่มจับใหม่แลปนี้"
LAP_STOPPED_NOT_COUNTED = "แลปที่แล้วไม่นับ (มีจอด/ช้าผิดปกติ) — เริ่มจับใหม่แลปนี้"
WAITING_FOR_REPEAT = "เทียบกับแลปที่ดีที่สุดแล้ว — ต้องพลาดซ้ำอีกแลปถึงจะเตือน"
"""Why the coach is silent, in the driver's language.

These are not coaching — they are the answer to "is this thing working?". The
pipeline cannot say anything useful until a reference lap exists and a mistake has
repeated, which takes three clean laps at best. From the seat, a blank panel for
three laps is indistinguishable from a crash, and a driver who concludes the overlay
is broken stops looking at it for the rest of the session.

Two of them describe the same event with different causes, and the split is not
pedantry: telling a driver who has just sat in the pit box that they "did not
complete the lap" reads as a bug in the tool, and costs it the trust it needs to be
looked at for the rest of the session.

They live here with `MESSAGES` so that every Thai string the driver reads is in one
file, and none of them are built at paint time.
"""


@dataclass(frozen=True)
class CoachingTip:
    corner_number: int
    cause: Cause
    magnitude: float
    """In the unit the message expects — metres, km/h, seconds, or a ratio."""

    time_lost: float | None = None
    """Seconds surrendered in this corner, or None when nobody computed it.

    None on every TECHNIQUE tip, and that is deliberate. Grip left unused is real, but
    converting it into seconds needs a minimum-lap-time solve that this project does
    not have; a plausible-looking figure invented here would break the rule the whole
    module rests on — that every number in a tip was computed by a rule. Silence about
    the cost is honest, a fabricated cost is not.
    """

    @property
    def kind(self) -> TipKind:
        return TipKind.TECHNIQUE if self.cause in TECHNIQUE_CAUSES else TipKind.RELATIVE

    @property
    def message(self) -> str:
        return MESSAGES[self.cause].format(corner=self.corner_number, value=self.magnitude)

    @property
    def key(self) -> tuple[int, Cause]:
        return (self.corner_number, self.cause)
