"""A simulated 'real user' for personal-training tests: everyday pointing with this user's own tremor
and an unusually strong, fast thumb-tap jolt (different from the synthetic training distribution),
recorded through the real engine's everyday recorder."""

from __future__ import annotations

import math
import threading
from pathlib import Path

import numpy as np

from wandpoint import engine as engine_mod
from wandpoint.protocol import Button, ButtonAction
from wandpoint.sim import WandPose

from conftest import make_rig


def simulate_user(directory: Path, minutes: float, seed: int = 0, jolt_deg: float = 3.5, jolt_hz: float = 19.0) -> list[Path]:
    rng = np.random.default_rng(seed)
    saved: list[Path] = []
    old = engine_mod.AUTO_CHUNK_FRAMES
    engine_mod.AUTO_CHUNK_FRAMES = 60 * 60  # one-minute chunks
    try:
        rig = make_rig(auto_record_dir=directory)
        rig.engine.on_auto_chunk = saved.append
        yaw, pitch = 0.0, 15.0
        t = 0.0
        n_total = int(minutes * 60 * 60)
        n = 0

        def tremor(tt: float) -> tuple[float, float]:
            return (0.1 * math.sin(2 * math.pi * 9.5 * tt) + 0.2 * math.sin(2 * math.pi * 0.5 * tt) + rng.normal(0, 0.015),
                    0.08 * math.sin(2 * math.pi * 8.0 * tt + 0.3) + 0.15 * math.sin(2 * math.pi * 0.7 * tt) + rng.normal(0, 0.015))

        def frame(y: float, p: float, roll: float = 0.0) -> None:
            nonlocal t, n
            dy, dp = tremor(t)
            rig.imu(WandPose(y + dy, p + dp, roll))
            t += 1 / 60
            n += 1

        while n < n_total:
            # move to a new target (minimum-jerk), hover, click with this user's jolt
            ty, tp = yaw + rng.uniform(-14, 14), float(np.clip(pitch + rng.uniform(-8, 8), 2, 28))
            steps = int(rng.uniform(0.25, 0.9) * 60)
            for i in range(1, steps + 1):
                s = i / steps
                s = 10 * s**3 - 15 * s**4 + 6 * s**5
                frame(yaw + (ty - yaw) * s, pitch + (tp - pitch) * s)
            yaw, pitch = ty, tp
            for _ in range(int(rng.uniform(0.25, 0.7) * 60)):
                frame(yaw, pitch)
            btn = Button.LEFT if rng.random() < 0.85 else Button.RIGHT
            rig.send(rig.sim.button(btn, ButtonAction.DOWN))
            for i in range(10):
                tt = i / 60
                env = jolt_deg * math.exp(-tt / 0.035) * math.sin(2 * math.pi * jolt_hz * tt)
                frame(yaw + 0.35 * env, pitch - env)
            rig.send(rig.sim.button(btn, ButtonAction.UP))
            for _ in range(int(rng.uniform(0.2, 0.6) * 60)):
                frame(yaw, pitch)
            if rng.random() < 0.08:  # occasionally rotate to landscape to type, then come back
                for i in range(1, 16):
                    frame(yaw, pitch, roll=i * 5.5)
                for _ in range(int(rng.uniform(1.0, 2.0) * 60)):
                    frame(yaw, pitch, roll=82.0)
                for i in range(15, -1, -1):
                    frame(yaw, pitch, roll=i * 5.5)
        rig.engine.on_phone_disconnected()
        for th in threading.enumerate():
            if th.name == "recorder-save":
                th.join()
    finally:
        engine_mod.AUTO_CHUNK_FRAMES = old
    return saved
