"""Replay a recorded session through a fresh engine and compare the three estimators."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from wandpoint.config import AppConfig, PointerMode
from wandpoint.desktop.win32_input import MouseController, RecordingMouseBackend
from wandpoint.protocol import ImuFlags, ImuPacket


def load_packets(path: Path) -> list[ImuPacket]:
    d = np.load(path, allow_pickle=False)
    pkts = []
    for i in range(len(d["t"])):
        pkts.append(ImuPacket(
            flags=ImuFlags(int(d["flags"][i])), seq=i & 0xFFFF, t_ms=float(d["t_ms"][i]),
            acc=tuple(d["acc"][i]), acc_g=tuple(d["acc_g"][i]), rot=tuple(d["rot"][i]),
            interval_ms=float(d["interval_ms"][i]), ori=tuple(d["ori"][i]), recv_s=float(d["t"][i]),
        ))
    return pkts


def replay(path: Path) -> dict[str, dict[str, float]]:
    from wandpoint.app import load_models
    from wandpoint.bench import FAKE_MONITOR
    from wandpoint.engine import Engine

    cfg = AppConfig()
    intent, fusion = load_models(cfg)
    eng = Engine(cfg, MouseController(RecordingMouseBackend()), [FAKE_MONITOR], intent=intent, fusion=fusion,
                 persist_settings=False)
    eng.on_phone_connected({})
    traces: dict[str, list[tuple[float, float]]] = {m.value: [] for m in PointerMode}
    for p in load_packets(path):
        eng.handle_packet(p)
        for m, tr in eng.traces.items():
            traces[m.value].append(tr.out)
    report: dict[str, dict[str, float]] = {}
    w = FAKE_MONITOR.rect.width
    for m, pts in traces.items():
        a = np.asarray(pts)
        if len(a) < 3:
            continue
        step = np.linalg.norm(np.diff(a, axis=0), axis=1) * w
        report[m] = {
            "frames": float(len(a)),
            "mean_step_px": float(step.mean()),
            "jitter_px_p50": float(np.percentile(step, 50)),
            "path_len_px": float(step.sum()),
        }
    return report
