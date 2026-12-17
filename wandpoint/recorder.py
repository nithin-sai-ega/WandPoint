"""Telemetry session recorder (.npz) for offline analysis, replay and regression tests."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from wandpoint import STATE_DIR

log = logging.getLogger(__name__)

RECORDINGS_DIR = STATE_DIR / "recordings"


class SessionRecorder:
    def __init__(self) -> None:
        self.frames: dict[str, list[Any]] = {}
        self.events: list[tuple[float, str, float, float, float]] = []  # t, kind, a, b, c
        self.path: Path | None = None
        self.started: float | None = None

    @property
    def active(self) -> bool:
        return self.started is not None

    def start(self, directory: Path = RECORDINGS_DIR) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"session-{time.strftime('%Y%m%d-%H%M%S')}.npz"
        self.frames = {}
        self.events = []
        self.started = time.perf_counter()
        log.info("recording to %s", self.path)
        return self.path

    def frame(self, **values: Any) -> None:
        if self.started is None:
            return
        for k, v in values.items():
            self.frames.setdefault(k, []).append(v)

    def event(self, t: float, kind: str, a: float = 0.0, b: float = 0.0, c: float = 0.0) -> None:
        if self.started is not None:
            self.events.append((t, kind, a, b, c))

    def stop(self) -> Path | None:
        if self.started is None or self.path is None:
            return None
        arrays: dict[str, np.ndarray] = {}
        for k, v in self.frames.items():
            try:
                arrays[k] = np.asarray(v, dtype=np.float64)
            except (ValueError, TypeError):
                arrays[k] = np.asarray([str(x) for x in v])
        if self.events:
            arrays["event_t"] = np.asarray([e[0] for e in self.events])
            arrays["event_kind"] = np.asarray([e[1] for e in self.events])
            arrays["event_args"] = np.asarray([e[2:] for e in self.events], dtype=np.float64)
        np.savez_compressed(self.path, **arrays)
        n = len(next(iter(self.frames.values()), []))
        log.info("saved %d frames to %s", n, self.path)
        self.started = None
        return self.path
