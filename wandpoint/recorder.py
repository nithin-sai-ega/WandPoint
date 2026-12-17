"""Telemetry session recorder (.npz) for offline analysis, replay, regression tests and personal training.

Two instances run in the app: the manual one behind the HUD's record button, and the everyday
auto-recorder that writes ~5 minute chunks to ``.wandpoint/recordings/auto`` (capped in size).
Only numbers are stored: sensor features, clicks, cursor output and webcam *anchor coordinates*.
Camera images never leave the camera thread.
"""

from __future__ import annotations

import itertools
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from wandpoint import STATE_DIR

log = logging.getLogger(__name__)

RECORDINGS_DIR = STATE_DIR / "recordings"
AUTO_DIR = RECORDINGS_DIR / "auto"
_SEQ = itertools.count(1)


def _to_arrays(frames: dict[str, list[Any]], events: list[tuple[float, str, float, float, float]]) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    for k, v in frames.items():
        try:
            arrays[k] = np.asarray(v, dtype=np.float64 if k in ("t", "t_ms") else np.float32)
        except (ValueError, TypeError):
            arrays[k] = np.asarray([str(x) for x in v])
    if events:
        arrays["event_t"] = np.asarray([e[0] for e in events])
        arrays["event_kind"] = np.asarray([e[1] for e in events])
        arrays["event_args"] = np.asarray([e[2:] for e in events], dtype=np.float64)
    return arrays


def prune_directory(directory: Path, cap_mb: float) -> list[Path]:
    """Delete the oldest .npz files until the directory is under ``cap_mb``."""
    files = sorted(directory.glob("*.npz"), key=lambda p: p.stat().st_mtime)
    total = sum(p.stat().st_size for p in files)
    removed: list[Path] = []
    while files and total > cap_mb * 1024 * 1024:
        victim = files.pop(0)
        total -= victim.stat().st_size
        victim.unlink(missing_ok=True)
        removed.append(victim)
    if removed:
        log.info("recording cap: removed %d old chunk(s) from %s", len(removed), directory)
    return removed


class SessionRecorder:
    def __init__(self, cap_mb: float | None = None) -> None:
        self.frames: dict[str, list[Any]] = {}
        self.events: list[tuple[float, str, float, float, float]] = []  # t, kind, a, b, c
        self.path: Path | None = None
        self.started: float | None = None
        self.cap_mb = cap_mb
        self.n_frames = 0

    @property
    def active(self) -> bool:
        return self.started is not None

    def start(self, directory: Path = RECORDINGS_DIR, prefix: str = "session") -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        # Unique even when two chunks start in the same second and the first is still being saved.
        self.path = directory / f"{prefix}-{stamp}-{next(_SEQ):04d}.npz"
        self.frames = {}
        self.events = []
        self.n_frames = 0
        self.started = time.perf_counter()
        if prefix == "session":
            log.info("recording to %s", self.path)
        return self.path

    def frame(self, **values: Any) -> None:
        if self.started is None:
            return
        for k, v in values.items():
            self.frames.setdefault(k, []).append(v)
        self.n_frames += 1

    def event(self, t: float, kind: str, a: float = 0.0, b: float = 0.0, c: float = 0.0) -> None:
        if self.started is not None:
            self.events.append((t, kind, a, b, c))

    def discard(self) -> None:
        self.frames, self.events, self.started, self.path, self.n_frames = {}, [], None, None, 0

    def stop(self, background: bool = False, on_saved: Callable[[Path], None] | None = None) -> Path | None:
        """Save and close the recording. ``background`` compresses on a worker thread (no frame hitch)."""
        if self.started is None or self.path is None:
            return None
        frames, events, path, n = self.frames, self.events, self.path, self.n_frames
        self.discard()
        cap = self.cap_mb

        def save() -> None:
            # Write-then-rename so a reader (the personal trainer) never sees a half-written file.
            tmp = path.with_name(path.name + ".part")
            with open(tmp, "wb") as fh:
                np.savez_compressed(fh, **_to_arrays(frames, events))
            tmp.replace(path)
            log.info("saved %d frames to %s", n, path)
            if cap is not None:
                prune_directory(path.parent, cap)
            if on_saved is not None:
                on_saved(path)

        if background:
            threading.Thread(target=save, name="recorder-save", daemon=False).start()
        else:
            save()
        return path
