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

import sys
import time
from collections.abc import Iterator

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QGuiApplication, QPainter, QPaintEvent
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
_MUTED = QColor(150, 150, 155)
"""Status text. Dimmer than a tip on purpose — it must be readable at a glance but
must never compete with actual coaching for the driver's attention."""

_PANEL = QColor(12, 12, 14, 190)

DELTA_FULL_SCALE = 1.0
"""Seconds at which the delta bar is fully extended. Beyond ~1s the driver has a
bigger problem than the bar can usefully express."""

_SHUTDOWN_TIMEOUT_MS = 5000
"""How long to wait for the telemetry worker to finish after the window closes.
Bounded rather than infinite: a wedged source must not leave a windowless process
running on the rig, and 5s is far longer than flushing a session's frames takes."""

OVERLAY_SIZE = (660, 210)
TOP_MARGIN = 24
"""Pixels below the top of the screen. Far enough down to clear a maximised window's
title bar, close enough to the top to sit above the car in a normal cockpit view."""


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

    def stop(self) -> None:
        """Shut the worker down from the GUI thread.

        `requestInterruption` alone is not enough: it is only read between frames, and
        a live source returns to this loop only when the game produces the next physics
        tick. A paused game, or one back on the monitor screen, never produces one — so
        the worker stays inside the source and the session's final flush never runs.
        `stop()` on the source is the half of shutdown that may cross threads.
        """
        self.requestInterruption()
        self._source.stop()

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
        # Never take focus on show(). Without this, appearing over a borderless-windowed
        # LMU pulls input focus off the game at the moment the overlay opens — which,
        # mid-session, means the driver's inputs stop reaching the car.
        #
        # WindowDoesNotAcceptFocus would be stronger, but it also kills keyPressEvent
        # (Escape to close) and makes the window awkward to drag. Until the position is
        # persisted the window still has to be movable by hand, so this is the right
        # trade for now; click-through belongs with saved geometry, not before it.
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        # Qt clears WA_QuitOnClose for Qt.Tool windows, treating them as transient
        # helpers of some *other* window this app does not have. Left alone, closing
        # the overlay leaves `exec()` spinning on a process with nothing on screen:
        # aboutToQuit never fires, the worker is never interrupted, and a recording
        # in progress is never written. Verified against PySide6 6.11.
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, True)
        self.resize(*OVERLAY_SIZE)
        self._place_top_centre()
        self._state: RenderState | None = None
        self._drag_origin = None

    def _place_top_centre(self) -> None:
        """Put the window somewhere the user can be told to look.

        A frameless translucent Qt.Tool window with no geometry is placed by the window
        manager, which on a multi-monitor rig can drop it on the wrong screen or behind
        the game's own HUD — indistinguishable, from the driver's seat, from the overlay
        never having started. Anchoring it to the primary screen makes "it did not
        appear" mean something.
        """
        screen = QGuiApplication.primaryScreen()
        if screen is None:  # no display attached; show() will fail anyway
            return
        available = screen.availableGeometry()
        self.move(
            available.left() + (available.width() - self.width()) // 2,
            available.top() + TOP_MARGIN,
        )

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

        if not state.tips:
            # An empty panel is how a crashed overlay looks too, and that is the
            # reading a driver defaults to. Say what is being waited for instead.
            if state.status is not None:
                painter.setPen(_MUTED)
                painter.drawText(
                    12, y, self.width() - 24, 20, Qt.AlignmentFlag.AlignLeft, state.status
                )
            return

        for tip in state.tips:
            # Technique tips have no seconds attached and none is invented for them, so
            # they are labelled by kind instead. Dimmer, too: "there is more here you
            # have never taken" is worth reading, but not over "you just lost time".
            technique = tip.time_lost is None
            painter.setPen(_MUTED if technique else _BEHIND)
            label = "เทคนิค" if technique else f"-{tip.time_lost:.2f}s"
            painter.drawText(12, y, 64, 20, Qt.AlignmentFlag.AlignLeft, label)
            painter.setPen(_MUTED if technique else _TEXT)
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
    app.aboutToQuit.connect(worker.stop)
    overlay.show()

    # Say where it is. A successful launch and a silent failure look identical from
    # the driver's seat, and on the rig that ambiguity costs a whole session.
    where = overlay.geometry()
    print(
        f"Overlay open at {where.x()},{where.y()} ({where.width()}x{where.height()}). "
        "Drag to move, Escape to close.\n"
        "It composites over LMU in borderless windowed mode only — in exclusive "
        "fullscreen the window exists but stays invisible.",
        # exec() below never returns until the window closes, so without an explicit
        # flush this sits in the buffer for the whole session whenever stdout is a pipe
        # rather than a terminal — precisely when someone is capturing a rig log.
        flush=True,
    )

    worker.start()
    code = app.exec()

    # Join before returning. `aboutToQuit` only *requests* interruption, so without
    # this the process tears down while the worker is still inside `source.close()` —
    # which for a recording session is where the .npz is actually written. A session
    # that has already been driven cannot be driven again, so losing it there is the
    # most expensive failure this file can have.
    if not worker.wait(_SHUTDOWN_TIMEOUT_MS):
        # Say so rather than exiting quietly. This timing out means the final flush did
        # not run, so a recording is short by whatever came after its last checkpoint —
        # and the user is the only one who can decide whether those laps mattered.
        print(
            "The telemetry thread did not stop within "
            f"{_SHUTDOWN_TIMEOUT_MS // 1000}s. A recording from this session is missing "
            "everything after its last checkpoint.",
            file=sys.stderr,
            flush=True,
        )
    return code
