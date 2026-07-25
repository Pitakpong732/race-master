"""The transparent overlay.

Holds no analysis logic — it renders `RenderState` and nothing else.

Two constraints shape this file:

1. **The paint path is on the 60Hz budget.** No allocation, no analysis, no string
   building beyond formatting numbers already computed upstream.
2. **Telemetry runs on a worker thread.** `CoachEngine.push` does per-lap work on
   the frame that ends a lap; doing that on the GUI thread would drop frames at
   exactly the moment the driver is crossing the line.

Compositing only works when the game runs in **borderless windowed** mode. Exclusive
fullscreen would need DirectX hooking, which is out of scope — the overlay simply
will not be visible, so tell the user rather than trying to work around it.
"""

from __future__ import annotations

import time
from collections.abc import Iterator

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPaintEvent
from PySide6.QtWidgets import QApplication, QWidget

from race_master.engine import CoachEngine, RenderState
from race_master.telemetry.frame import TelemetryFrame
from race_master.telemetry.source import TelemetrySource

_THAI_FONTS = ["Leelawadee UI", "Noto Sans Thai", "Thonburi", "Tahoma"]
"""Qt picks the first family that exists. A comma-joined string would *not* work —
QFont treats that as one family name — so this must go through setFamilies()."""

_AHEAD = QColor(80, 220, 120)
_BEHIND = QColor(240, 90, 90)
_TEXT = QColor(235, 235, 235)
_PANEL = QColor(12, 12, 14, 190)

DELTA_FULL_SCALE = 1.0
"""Seconds at which the delta bar is fully extended. Beyond ~1s the driver has a
bigger problem than the bar can usefully express."""


def _font(size: int, bold: bool = False) -> QFont:
    font = QFont()
    font.setFamilies(_THAI_FONTS)
    font.setPointSize(size)
    font.setBold(bold)
    return font


class TelemetryWorker(QThread):
    state_ready = Signal(object)

    def __init__(self, source: TelemetrySource, engine: CoachEngine, realtime: bool) -> None:
        super().__init__()
        self._source = source
        self._engine = engine
        self._realtime = realtime

    def run(self) -> None:
        started = time.perf_counter()
        origin: float | None = None
        frame: TelemetryFrame
        frames: Iterator[TelemetryFrame] = iter(self._source)
        for frame in frames:
            if self._realtime:
                origin = frame.elapsed_time if origin is None else origin
                # Pace replayed sessions to wall clock so the overlay behaves exactly
                # as it would live. Live sources are already paced by the game.
                lag = (frame.elapsed_time - origin) - (time.perf_counter() - started)
                if lag > 0:
                    time.sleep(lag)
            self.state_ready.emit(self._engine.push(frame))
            if self.isInterruptionRequested():
                break
        self._source.close()


class Overlay(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        # Click-through would be better, but the window must stay draggable until
        # position is persisted in settings.
        self.resize(660, 210)
        self._state: RenderState | None = None
        self._drag_origin = None

    def apply(self, state: RenderState) -> None:
        self._state = state
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt override)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_PANEL)
        painter.drawRoundedRect(self.rect(), 10, 10)

        state = self._state
        if state is None:
            return

        self._paint_delta(painter, state)
        self._paint_readout(painter, state)
        self._paint_tips(painter, state)

    def _paint_delta(self, painter: QPainter, state: RenderState) -> None:
        width = self.width() - 24
        centre = 12 + width / 2
        painter.setBrush(QColor(255, 255, 255, 30))
        painter.drawRect(12, 12, width, 22)

        if state.delta is None:
            return
        fraction = max(-1.0, min(1.0, state.delta / DELTA_FULL_SCALE))
        painter.setBrush(_BEHIND if state.delta > 0 else _AHEAD)
        painter.drawRect(
            int(min(centre, centre + fraction * width / 2)), 12, int(abs(fraction) * width / 2), 22
        )

        painter.setPen(_TEXT)
        painter.setFont(_font(13, bold=True))
        painter.drawText(12, 12, width, 22, Qt.AlignmentFlag.AlignCenter, f"{state.delta:+.2f}")
        painter.setPen(Qt.PenStyle.NoPen)

    def _paint_readout(self, painter: QPainter, state: RenderState) -> None:
        painter.setPen(_TEXT)
        painter.setFont(_font(11))
        best = f"{state.best_lap_time:.2f}" if state.best_lap_time else "--"
        last = f"{state.last_lap_time:.2f}" if state.last_lap_time else "--"
        painter.drawText(
            12,
            46,
            self.width() - 24,
            18,
            Qt.AlignmentFlag.AlignLeft,
            f"LAP {state.lap_number}   {state.speed_kmh:5.0f} km/h   G{state.gear}"
            f"   last {last}   best {best}",
        )

    def _paint_tips(self, painter: QPainter, state: RenderState) -> None:
        painter.setFont(_font(12))
        metrics = QFontMetrics(painter.font())
        width = self.width() - 88
        y = 76
        for tip in state.tips:
            painter.setPen(_BEHIND)
            painter.drawText(12, y, 64, 20, Qt.AlignmentFlag.AlignLeft, f"-{tip.time_lost:.2f}s")
            painter.setPen(_TEXT)
            # Elide rather than clip: a tip cut mid-word reads as a rendering bug, and
            # message length varies with the magnitude formatted into it.
            text = metrics.elidedText(tip.message, Qt.TextElideMode.ElideRight, width)
            painter.drawText(76, y, width, 20, Qt.AlignmentFlag.AlignLeft, text)
            y += 26

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if event.key() == Qt.Key.Key_Escape:
            self.close()

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt override)
        self._drag_origin = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if self._drag_origin is not None:
            self.move(event.globalPosition().toPoint() - self._drag_origin)


def run(source: TelemetrySource, engine: CoachEngine, realtime: bool = True) -> int:
    app = QApplication([])
    overlay = Overlay()
    worker = TelemetryWorker(source, engine, realtime)
    worker.state_ready.connect(overlay.apply)
    app.aboutToQuit.connect(worker.requestInterruption)
    overlay.show()
    worker.start()
    return app.exec()
