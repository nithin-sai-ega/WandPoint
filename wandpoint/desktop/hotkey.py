"""Global safety hotkey (default Ctrl+Alt+W) that toggles cursor output, via GetAsyncKeyState polling."""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
from typing import Callable

log = logging.getLogger(__name__)

_MODS = {"ctrl": 0x11, "control": 0x11, "alt": 0x12, "shift": 0x10, "win": 0x5B}
_NAMED = {"esc": 0x1B, "space": 0x20, "f8": 0x77, "f9": 0x78, "f10": 0x79, "pause": 0x13}


def parse_hotkey(spec: str) -> list[int]:
    keys: list[int] = []
    for part in spec.lower().replace(" ", "").split("+"):
        if part in _MODS:
            keys.append(_MODS[part])
        elif part in _NAMED:
            keys.append(_NAMED[part])
        elif len(part) == 1 and part.isalnum():
            keys.append(ord(part.upper()))
        else:
            raise ValueError(f"unsupported key '{part}' in hotkey '{spec}'")
    if not keys:
        raise ValueError("empty hotkey")
    return keys


class HotkeyWatcher:
    def __init__(self, spec: str, callback: Callable[[], None], poll_hz: float = 40.0) -> None:
        self.keys = parse_hotkey(spec)
        self.spec = spec
        self.callback = callback
        self.period = 1.0 / poll_hz
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="hotkey", daemon=True)

    def start(self) -> None:
        if sys.platform != "win32":
            log.info("hotkey watcher disabled (not Windows)")
            return
        self._thread.start()
        log.info("safety hotkey %s toggles cursor output", self.spec)

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        get = ctypes.windll.user32.GetAsyncKeyState
        was_down = False
        while not self._stop.wait(self.period):
            down = all(get(k) & 0x8000 for k in self.keys)
            if down and not was_down:
                try:
                    self.callback()
                except Exception:  # noqa: BLE001 - never let the watcher thread die
                    log.exception("hotkey callback failed")
            was_down = down
