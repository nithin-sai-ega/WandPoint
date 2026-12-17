"""Milestone 6: end-to-end. Synthetic phone over real WSS + synthetic webcam frames in the camera
thread -> neural engine (TCN + fusion) -> recording SendInput backend."""

from __future__ import annotations

import asyncio
import time

import pytest

from wandpoint.bench import FAKE_MONITOR
from wandpoint.clutch import ClutchState
from wandpoint.config import AppConfig
from wandpoint.desktop.win32_input import MouseController, RecordingMouseBackend
from wandpoint.engine import Engine
from wandpoint.ml.calibrate import CalibrationProfile
from wandpoint.ml.inference import FusionRuntime, IntentRuntime
from wandpoint.pointer import CamMapping, RayMapping
from wandpoint.server.app import WandServer
from wandpoint.server.certs import client_ssl_context
from wandpoint.sim import run_simulated_phone
from wandpoint.vision.camera import CameraThread, SyntheticSource

from conftest import needs_checkpoints


@needs_checkpoints
def test_full_stack(tmp_path, ckpt_dir):
    async def scenario():
        loop = asyncio.get_running_loop()
        cfg = AppConfig()
        cfg.vision.enabled = True  # exercise the optional webcam path end to end
        backend = RecordingMouseBackend()
        profile = CalibrationProfile(RayMapping(36.0, 21.0), CamMapping(), (0.0, 15.0), (0.4, 0.6, 0.12),
                                     None, "TEST")
        engine = Engine(
            cfg, MouseController(backend), [FAKE_MONITOR],
            intent=IntentRuntime(ckpt_dir / "imu_intent_tcn.pt"), fusion=FusionRuntime(ckpt_dir / "fusion_pointer.pt"),
            profile=profile, persist_settings=False,
        )
        engine.set_dispatcher(loop.call_soon_threadsafe)
        camera = CameraThread(cfg.vision, on_frame=lambda: loop.call_soon_threadsafe(engine.on_vision_frame),
                              source_factory=lambda: SyntheticSource())
        engine.vision = camera
        transitions = []
        orig = engine._on_transition
        engine._on_transition = lambda tr: (transitions.append((tr.old, tr.new)), orig(tr))  # type: ignore[method-assign]

        srv = WandServer(engine, host="127.0.0.1", https_port=0, http_port=0, cert_dir=tmp_path,
                         frame_provider=camera.jpeg, lan_ips=["127.0.0.1"])
        await srv.start()
        camera.start()
        try:
            await asyncio.sleep(0.5)
            ctx = client_ssl_context(srv.info.cert_paths)
            stats = await run_simulated_phone(f"wss://127.0.0.1:{srv.info.https_port}/ws", ctx, seconds=8.5)
            snap = engine.hud_snapshot()
        finally:
            camera.stop()
            await srv.stop()
        return backend, stats, snap, transitions

    t0 = time.perf_counter()
    backend, stats, snap, transitions = asyncio.run(scenario())

    assert stats["imu_packets"] >= 480
    assert stats["rtt_ms_mean"] < 50
    moves = backend.of_kind("move")
    assert len(moves) > 200
    assert [e.args for e in backend.of_kind("button")] == [("left", True), ("left", False)]
    assert sum(e.args[0] for e in backend.of_kind("wheel")) < 0  # natural scroll, finger up
    assert (ClutchState.AIMING, ClutchState.PAUSED_HORIZONTAL) in transitions
    assert (ClutchState.PAUSED_HORIZONTAL, ClutchState.AIMING) in transitions
    # Landscape window (6.0-7.5 s of the script): the cursor must not move while paused.
    t_pause = [e.t for e in moves]
    gaps = [b - a for a, b in zip(t_pause, t_pause[1:])]
    assert max(gaps) > 0.8
    # Telemetry made it to the HUD.
    assert snap["nn"]["loaded"] and snap["nn"]["fusion_loaded"]
    assert snap["latency"]["pipeline_ms"]["p95"] < 5.0
    assert snap["latency"]["infer_ms"]["mean"] < 2.0
    assert snap["rates"]["vision_fps"] > 10
    assert snap["vision"]["hand"] is not None
    assert time.perf_counter() - t0 < 30
