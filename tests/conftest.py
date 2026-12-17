from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from wandpoint import CHECKPOINT_DIR
from wandpoint.bench import FAKE_MONITOR
from wandpoint.config import AppConfig
from wandpoint.desktop.win32_input import MouseController, RecordingMouseBackend
from wandpoint.engine import Engine
from wandpoint.ml.train import FUSION_FILE, TCN_FILE
from wandpoint.sim import PhoneSimulator, WandPose
from wandpoint.vision.types import Anchor, VisionResult


class SimClock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


@dataclass
class FakeVision:
    clock: SimClock
    hand: Anchor | None = None
    face: Anchor | None = None
    vote: float = 0.0
    overlay: dict[str, Any] = field(default_factory=dict)

    def latest(self) -> VisionResult | None:
        if self.hand is None and self.face is None:
            return None
        return VisionResult(self.clock.t, self.hand, self.face, 5.0, 30.0, "fake", 480, 360, self.vote)

    def set_overlay(self, info: dict[str, Any]) -> None:
        self.overlay = info

    def stats(self) -> dict[str, Any]:
        return {"fps": 30.0, "proc_ms": 5.0, "backend": "fake", "camera": "fake", "error": None}


@dataclass
class Rig:
    engine: Engine
    backend: RecordingMouseBackend
    sim: PhoneSimulator
    clock: SimClock

    def imu(self, pose: WandPose, extra_rate: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        self.clock.t += 1.0 / self.sim.rate
        p = self.sim.imu(pose, extra_rate)
        p.recv_s = self.clock.t
        self.engine.handle_packet(p)

    def hold(self, pose: WandPose, seconds: float) -> None:
        for _ in range(int(seconds * self.sim.rate)):
            self.imu(pose)

    def send(self, pkt: Any) -> None:
        pkt.recv_s = self.clock.t
        self.engine.handle_packet(pkt)


def make_rig(cfg: AppConfig | None = None, *, intent=None, fusion=None, profile=None, vision=None,
             clock=None, auto_record_dir: Path | None = None) -> Rig:
    cfg = cfg or AppConfig()
    if vision is not None:
        cfg.vision.enabled = True  # the webcam is off by default; tests that pass one mean to use it
    clock = clock or SimClock()
    backend = RecordingMouseBackend()
    eng = Engine(cfg, MouseController(backend), [FAKE_MONITOR], intent=intent, fusion=fusion, profile=profile,
                 vision=vision, clock=clock, persist_settings=False, auto_record_dir=auto_record_dir)
    eng.on_phone_connected({})
    return Rig(eng, backend, PhoneSimulator(rate_hz=60.0), clock)


@pytest.fixture
def rig() -> Rig:
    return make_rig()


def checkpoints_available() -> bool:
    return (CHECKPOINT_DIR / TCN_FILE).exists() and (CHECKPOINT_DIR / FUSION_FILE).exists()


needs_checkpoints = pytest.mark.skipif(not checkpoints_available(), reason="run `python -m wandpoint train` first")


@pytest.fixture
def ckpt_dir() -> Path:
    return CHECKPOINT_DIR
