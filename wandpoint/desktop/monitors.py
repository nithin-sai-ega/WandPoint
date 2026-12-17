"""Monitor enumeration (physical pixels, per-monitor DPI aware)."""

from __future__ import annotations

import ctypes
import logging
import sys
from ctypes import wintypes
from dataclasses import dataclass

log = logging.getLogger(__name__)

IS_WINDOWS = sys.platform == "win32"

DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)
_dpi_done = False


def set_dpi_awareness() -> str:
    """Make this process per-monitor DPI aware so all coordinates are physical pixels."""
    global _dpi_done
    if not IS_WINDOWS or _dpi_done:
        return "skipped"
    _dpi_done = True
    user32 = ctypes.windll.user32
    try:
        if user32.SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2):
            return "per-monitor-v2"
    except AttributeError:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return "per-monitor"
    except (AttributeError, OSError):
        user32.SetProcessDPIAware()
        return "system"


@dataclass(frozen=True, slots=True)
class Rect:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


@dataclass(frozen=True, slots=True)
class Monitor:
    device: str
    rect: Rect
    work: Rect
    primary: bool
    dpi: int
    width_mm: int
    height_mm: int

    @property
    def scale_percent(self) -> int:
        return round(self.dpi / 96 * 100)

    def describe(self) -> str:
        return (
            f"{self.device} {self.rect.width}x{self.rect.height} @({self.rect.left},{self.rect.top}) "
            f"{self.scale_percent}%{' primary' if self.primary else ''} {self.width_mm}x{self.height_mm}mm"
        )


if IS_WINDOWS:
    class _MONITORINFOEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
            ("szDevice", wintypes.WCHAR * 32),
        ]

    _MonitorEnumProc = ctypes.WINFUNCTYPE(
        ctypes.c_int, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.LPARAM
    )


def _physical_size_mm(device: str) -> tuple[int, int]:
    gdi32 = ctypes.windll.gdi32
    gdi32.CreateDCW.restype = wintypes.HDC
    gdi32.CreateDCW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.c_void_p]
    gdi32.GetDeviceCaps.argtypes = [wintypes.HDC, ctypes.c_int]
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    hdc = gdi32.CreateDCW("DISPLAY", device, None, None)
    if not hdc:
        return 0, 0
    try:
        return gdi32.GetDeviceCaps(hdc, 4), gdi32.GetDeviceCaps(hdc, 6)  # HORZSIZE, VERTSIZE
    finally:
        gdi32.DeleteDC(hdc)


def enumerate_monitors() -> list[Monitor]:
    if not IS_WINDOWS:
        return [Monitor("virtual", Rect(0, 0, 1920, 1080), Rect(0, 0, 1920, 1080), True, 96, 527, 296)]
    set_dpi_awareness()
    user32 = ctypes.windll.user32
    monitors: list[Monitor] = []

    def _cb(hmon: int, hdc: int, rect: ctypes.c_void_p, lparam: int) -> int:
        info = _MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(_MONITORINFOEXW)
        user32.GetMonitorInfoW(hmon, ctypes.byref(info))
        dpi_x, dpi_y = wintypes.UINT(), wintypes.UINT()
        try:
            ctypes.windll.shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dpi_x), ctypes.byref(dpi_y))
            dpi = int(dpi_x.value)
        except (AttributeError, OSError):
            dpi = 96
        r, w = info.rcMonitor, info.rcWork
        wmm, hmm = _physical_size_mm(info.szDevice)
        monitors.append(Monitor(
            device=info.szDevice,
            rect=Rect(r.left, r.top, r.right, r.bottom),
            work=Rect(w.left, w.top, w.right, w.bottom),
            primary=bool(info.dwFlags & 1),
            dpi=dpi,
            width_mm=wmm,
            height_mm=hmm,
        ))
        return 1

    user32.EnumDisplayMonitors(None, None, _MonitorEnumProc(_cb), 0)
    return monitors


def virtual_screen() -> Rect:
    if not IS_WINDOWS:
        return Rect(0, 0, 1920, 1080)
    set_dpi_awareness()
    gsm = ctypes.windll.user32.GetSystemMetrics
    x, y, w, h = gsm(76), gsm(77), gsm(78), gsm(79)  # SM_XVIRTUALSCREEN.. SM_CYVIRTUALSCREEN
    return Rect(x, y, x + w, y + h)


def select_target(monitors: list[Monitor], spec: str) -> Rect:
    """Resolve the configured target monitor to a pixel rectangle."""
    if not monitors:
        return virtual_screen()
    spec_l = spec.lower()
    if spec_l == "all":
        return virtual_screen()
    if spec_l == "primary":
        return next((m.rect for m in monitors if m.primary), monitors[0].rect)
    for m in monitors:
        if m.device.lower() == spec_l:
            return m.rect
    if spec_l != "auto":
        log.warning("target monitor %s not found; using auto", spec)
    # auto: the physically largest display (the external monitor the webcam sits on)
    best = max(monitors, key=lambda m: (m.width_mm * m.height_mm, m.rect.width * m.rect.height, m.primary))
    return best.rect


def target_monitor(monitors: list[Monitor], spec: str) -> Monitor | None:
    rect = select_target(monitors, spec)
    return next((m for m in monitors if m.rect == rect), None)
