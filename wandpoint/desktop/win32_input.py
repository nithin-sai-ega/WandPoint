"""Native Win32 ``SendInput`` mouse backend plus a recording backend for tests.

Absolute moves use MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK, normalising
physical pixel coordinates over the whole virtual desktop to 0..65535, so
multi-monitor layouts with mixed DPI work once the process is DPI aware.
"""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

from wandpoint.desktop.monitors import Rect, set_dpi_awareness, virtual_screen

log = logging.getLogger(__name__)
IS_WINDOWS = sys.platform == "win32"

INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_HWHEEL = 0x1000
MOUSEEVENTF_MOVE_NOCOALESCE = 0x2000
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

ULONG_PTR = ctypes.c_size_t


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


class MouseButton(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    MIDDLE = "middle"


_BUTTON_FLAGS = {
    MouseButton.LEFT: (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
    MouseButton.RIGHT: (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
    MouseButton.MIDDLE: (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
}

# Tag our synthetic events so they can be told apart (e.g. by hooks) if ever needed.
WANDPOINT_EXTRA_INFO = 0x57504E54  # "WPNT"


def double_click_time_s() -> float:
    """The user's Windows double-click speed (Control Panel > Mouse), 0.5 s elsewhere."""
    if IS_WINDOWS:
        try:
            ms = int(ctypes.windll.user32.GetDoubleClickTime())
            if 100 <= ms <= 5000:
                return ms / 1000.0
        except (AttributeError, OSError):
            pass
    return 0.5


def normalize_absolute(x: float, y: float, vs: Rect) -> tuple[int, int]:
    nx = round((x - vs.left) * 65535 / max(vs.width - 1, 1))
    ny = round((y - vs.top) * 65535 / max(vs.height - 1, 1))
    return max(0, min(65535, nx)), max(0, min(65535, ny))


class MouseBackend(Protocol):
    def move_to(self, x: float, y: float) -> None: ...
    def button(self, button: MouseButton, down: bool) -> None: ...
    def wheel(self, delta: int) -> None: ...
    def hwheel(self, delta: int) -> None: ...
    def cursor_pos(self) -> tuple[int, int]: ...
    def refresh_layout(self) -> None: ...


class Win32MouseBackend:
    def __init__(self) -> None:
        if not IS_WINDOWS:
            raise RuntimeError("Win32MouseBackend requires Windows")
        set_dpi_awareness()
        self._user32 = ctypes.windll.user32
        self._user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
        self._user32.SendInput.restype = wintypes.UINT
        self._vs = virtual_screen()
        self._failures = 0
        assert ctypes.sizeof(INPUT) == (40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)

    def refresh_layout(self) -> None:
        self._vs = virtual_screen()

    def _send(self, flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> None:
        inp = INPUT(type=INPUT_MOUSE)
        inp.mi = MOUSEINPUT(dx, dy, ctypes.c_uint32(data).value, flags, 0, WANDPOINT_EXTRA_INFO)
        sent = self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
        if sent != 1:
            self._failures += 1
            if self._failures in (1, 10, 100):
                # Typically UIPI: the foreground window belongs to an elevated process.
                log.warning("SendInput blocked (error %d, %d total)", ctypes.GetLastError(), self._failures)

    def move_to(self, x: float, y: float) -> None:
        nx, ny = normalize_absolute(x, y, self._vs)
        self._send(
            MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK | MOUSEEVENTF_MOVE_NOCOALESCE, nx, ny
        )

    def button(self, button: MouseButton, down: bool) -> None:
        down_flag, up_flag = _BUTTON_FLAGS[button]
        self._send(down_flag if down else up_flag)

    def wheel(self, delta: int) -> None:
        self._send(MOUSEEVENTF_WHEEL, data=delta)

    def hwheel(self, delta: int) -> None:
        self._send(MOUSEEVENTF_HWHEEL, data=delta)

    def cursor_pos(self) -> tuple[int, int]:
        pt = wintypes.POINT()
        self._user32.GetCursorPos(ctypes.byref(pt))
        return pt.x, pt.y


@dataclass
class RecordedEvent:
    kind: str
    args: tuple[float | int | str | bool, ...]
    t: float = field(default_factory=time.perf_counter)


class RecordingMouseBackend:
    """In-memory backend used by tests and dry runs; never touches the real cursor."""

    def __init__(self, virtual: Rect | None = None) -> None:
        self.vs = virtual or Rect(0, 0, 3840, 2160)
        self.events: list[RecordedEvent] = []
        self.pos: tuple[float, float] = (self.vs.width / 2, self.vs.height / 2)
        self.buttons: dict[MouseButton, bool] = {b: False for b in MouseButton}
        self._lock = threading.Lock()

    def refresh_layout(self) -> None:
        return None

    def move_to(self, x: float, y: float) -> None:
        with self._lock:
            self.pos = (x, y)
            self.events.append(RecordedEvent("move", (x, y)))

    def button(self, button: MouseButton, down: bool) -> None:
        with self._lock:
            self.buttons[button] = down
            self.events.append(RecordedEvent("button", (button.value, down)))

    def wheel(self, delta: int) -> None:
        with self._lock:
            self.events.append(RecordedEvent("wheel", (delta,)))

    def hwheel(self, delta: int) -> None:
        with self._lock:
            self.events.append(RecordedEvent("hwheel", (delta,)))

    def cursor_pos(self) -> tuple[int, int]:
        return round(self.pos[0]), round(self.pos[1])

    def of_kind(self, kind: str) -> list[RecordedEvent]:
        with self._lock:
            return [e for e in self.events if e.kind == kind]


class MouseController:
    """Stateful layer: tracks held buttons (never leaves one stuck), wheel accumulation, gating."""

    def __init__(self, backend: MouseBackend) -> None:
        self.backend = backend
        self.enabled = True
        self.held: set[MouseButton] = set()
        self._wheel_acc = 0.0
        self._hwheel_acc = 0.0
        self.last_xy: tuple[float, float] | None = None
        self.moves = 0

    def set_enabled(self, enabled: bool) -> None:
        if not enabled:
            self.release_all()
        self.enabled = enabled

    def move_to(self, x: float, y: float) -> None:
        if not self.enabled:
            return
        self.backend.move_to(x, y)
        self.last_xy = (x, y)
        self.moves += 1

    def press(self, button: MouseButton) -> None:
        if not self.enabled or button in self.held:
            return
        self.backend.button(button, True)
        self.held.add(button)

    def release(self, button: MouseButton) -> None:
        if button not in self.held:
            return
        self.backend.button(button, False)
        self.held.discard(button)

    def release_all(self) -> None:
        for b in list(self.held):
            self.release(b)

    def scroll(self, wheel_units: float, hwheel_units: float) -> None:
        if not self.enabled:
            return
        self._wheel_acc += wheel_units
        self._hwheel_acc += hwheel_units
        w = int(self._wheel_acc)
        h = int(self._hwheel_acc)
        if w:
            self.backend.wheel(w)
            self._wheel_acc -= w
        if h:
            self.backend.hwheel(h)
            self._hwheel_acc -= h

    def cursor_pos(self) -> tuple[int, int]:
        return self.backend.cursor_pos()
