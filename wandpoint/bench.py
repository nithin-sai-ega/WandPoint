"""Latency benchmarks: model inference (torch / ONNX Runtime) and the full per-packet engine pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wandpoint import CHECKPOINT_DIR
from wandpoint.config import AppConfig
from wandpoint.desktop.monitors import Monitor, Rect
from wandpoint.desktop.win32_input import MouseController, RecordingMouseBackend
from wandpoint.ml.features import N_FUSION_FEATURES, N_IMU_FEATURES
from wandpoint.ml.inference import FusionRuntime, IntentRuntime
from wandpoint.ml.train import FUSION_FILE, TCN_FILE
from wandpoint.sim import PhoneSimulator, WandPose

FAKE_MONITOR = Monitor("\\\\.\\BENCH", Rect(0, 0, 3840, 2160), Rect(0, 0, 3840, 2100), True, 144, 600, 340)


@dataclass
class BenchResult:
    name: str
    mean_us: float
    p50_us: float
    p99_us: float

    def row(self) -> str:
        return f"{self.name:<34} mean {self.mean_us:8.1f} us   p50 {self.p50_us:8.1f} us   p99 {self.p99_us:8.1f} us"


def _stats(name: str, samples: list[float]) -> BenchResult:
    a = np.asarray(samples) * 1e6
    return BenchResult(name, float(a.mean()), float(np.percentile(a, 50)), float(np.percentile(a, 99)))


def bench_models(ckpt_dir: Path = CHECKPOINT_DIR, n: int = 2000) -> list[BenchResult]:
    out: list[BenchResult] = []
    rng = np.random.default_rng(0)
    for runtime in ("torch", "onnx"):
        if runtime == "onnx" and not (ckpt_dir / TCN_FILE).with_suffix(".onnx").exists():
            continue
        intent = IntentRuntime(ckpt_dir / TCN_FILE, runtime)
        if intent.runtime != runtime:
            continue
        feats = rng.normal(0, 0.3, (n, N_IMU_FEATURES)).astype(np.float32)
        for f in feats[:50]:
            intent.step(f)
        ts = []
        for f in feats:
            t0 = time.perf_counter()
            intent.step(f)
            ts.append(time.perf_counter() - t0)
        out.append(_stats(f"IMUIntentTCN step ({runtime})", ts))
        fusion = FusionRuntime(ckpt_dir / FUSION_FILE, runtime)
        ff = rng.normal(0, 0.3, (n, N_FUSION_FEATURES)).astype(np.float32)
        for f in ff[:50]:
            fusion.step(f)
        ts = []
        for f in ff:
            t0 = time.perf_counter()
            fusion.step(f)
            ts.append(time.perf_counter() - t0)
        out.append(_stats(f"FusionPointerNet step ({runtime})", ts))
    return out


def bench_engine(ckpt_dir: Path = CHECKPOINT_DIR, n: int = 2000, runtime: str = "auto") -> BenchResult:
    from wandpoint.engine import Engine
    from wandpoint.ml.calibrate import CalibrationProfile
    from wandpoint.pointer import CamMapping, RayMapping

    cfg = AppConfig()
    cfg.ml.runtime = runtime
    mouse = MouseController(RecordingMouseBackend())
    intent = IntentRuntime(ckpt_dir / TCN_FILE, runtime) if (ckpt_dir / TCN_FILE).exists() else None
    fusion = FusionRuntime(ckpt_dir / FUSION_FILE, runtime) if (ckpt_dir / FUSION_FILE).exists() else None
    profile = CalibrationProfile(RayMapping(), CamMapping(), (0.0, 15.0), None, None, "bench")
    eng = Engine(cfg, mouse, [FAKE_MONITOR], intent=intent, fusion=fusion, profile=profile, persist_settings=False)
    eng.on_phone_connected({})
    sim = PhoneSimulator(rate_hz=60.0)
    ts = []
    for i in range(n + 50):
        t = i / 60.0
        pkt = sim.imu(WandPose(10 * np.sin(t), 15 + 5 * np.cos(1.3 * t)))
        t0 = time.perf_counter()
        pkt.recv_s = t0
        eng.handle_packet(pkt)
        if i >= 50:
            ts.append(time.perf_counter() - t0)
    return _stats(f"engine per IMU packet ({intent.runtime if intent else 'no-nn'})", ts)


def run_all(ckpt_dir: Path = CHECKPOINT_DIR) -> list[BenchResult]:
    results = bench_models(ckpt_dir)
    results.append(bench_engine(ckpt_dir, runtime="torch"))
    if (ckpt_dir / TCN_FILE).with_suffix(".onnx").exists():
        results.append(bench_engine(ckpt_dir, runtime="onnx"))
    return results
