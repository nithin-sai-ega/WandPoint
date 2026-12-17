"""Process wiring: server + engine + camera thread + hotkey."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from wandpoint import CHECKPOINT_DIR, REPO_ROOT
from wandpoint.config import AppConfig, PointerMode
from wandpoint.desktop.monitors import enumerate_monitors, set_dpi_awareness, virtual_screen
from wandpoint.desktop.win32_input import MouseBackend, MouseController, RecordingMouseBackend, Win32MouseBackend
from wandpoint.engine import Engine
from wandpoint.ml.calibrate import CalibrationProfile
from wandpoint.ml.inference import FusionRuntime, IntentRuntime
from wandpoint.ml.personal import PersonalTrainer, personal_tcn_path
from wandpoint.ml.train import FUSION_FILE, TCN_FILE
from wandpoint.recorder import AUTO_DIR
from wandpoint.server.app import WandServer
from wandpoint.server.qr import terminal_qr

log = logging.getLogger(__name__)


def checkpoint_dir(cfg: AppConfig) -> Path:
    p = Path(cfg.ml.checkpoint_dir)
    return p if p.is_absolute() else REPO_ROOT / p


def load_models(cfg: AppConfig) -> tuple[IntentRuntime | None, FusionRuntime | None]:
    d = checkpoint_dir(cfg)
    intent = fusion = None
    personal = personal_tcn_path()
    if personal.exists():
        try:
            intent = IntentRuntime(personal, cfg.ml.runtime, cfg.ml.torch_threads)
        except (OSError, RuntimeError, KeyError) as exc:
            log.warning("personal intent model unreadable (%s); using the baseline", exc)
    if intent is None and (d / TCN_FILE).exists():
        intent = IntentRuntime(d / TCN_FILE, cfg.ml.runtime, cfg.ml.torch_threads)
    elif intent is None:
        log.warning("no %s in %s - run `wandpoint train`; using heuristic recoil gate", TCN_FILE, d)
    if (d / FUSION_FILE).exists():
        fusion = FusionRuntime(d / FUSION_FILE, cfg.ml.runtime, cfg.ml.torch_threads)
    return intent, fusion


def banner(server: WandServer) -> str:
    info = server.info
    lines = [
        "",
        "=" * 64,
        " WandPoint is running",
        f"   1) one-time: on the iPhone open {info.setup_url} and trust the certificate",
        f"   2) touch deck:  {info.phone_url}",
        f"   desktop HUD:    {info.hud_url}",
        "   safety: Ctrl+Alt+W toggles cursor output   |   Ctrl+C quits",
        "=" * 64,
        " Scan with the iPhone camera (setup page):",
        terminal_qr(info.setup_url),
    ]
    return "\n".join(lines)


async def run_app(cfg: AppConfig, *, dry_run: bool = False, vision: bool = True, open_hud: bool = True) -> None:
    set_dpi_awareness()
    monitors = enumerate_monitors()
    for m in monitors:
        log.info("monitor %s", m.describe())
    backend: MouseBackend = RecordingMouseBackend(virtual_screen()) if dry_run else Win32MouseBackend()
    mouse = MouseController(backend)
    intent, fusion = load_models(cfg)
    profile = CalibrationProfile.load()
    if profile is not None:
        log.info("loaded calibration profile (%s)", profile.monitor)

    from wandpoint.desktop.calibration_overlay import TkCalibrationOverlay
    from wandpoint.desktop.hotkey import HotkeyWatcher

    loop = asyncio.get_running_loop()
    engine = Engine(cfg, mouse, monitors, intent=intent, fusion=fusion, profile=profile,
                    overlay_factory=TkCalibrationOverlay,
                    # A dry run is for testing: never let it feed the personal model.
                    auto_record_dir=AUTO_DIR if cfg.ml.auto_record and not dry_run else None,
                    auto_record_cap_mb=cfg.ml.auto_record_cap_mb)
    engine.set_dispatcher(loop.call_soon_threadsafe)

    baseline_tcn = checkpoint_dir(cfg) / TCN_FILE
    if baseline_tcn.exists():
        def swap_model(path: Path) -> None:
            # Load in the trainer's thread; only the pointer swap happens on the engine thread.
            runtime = IntentRuntime(path, cfg.ml.runtime, cfg.ml.torch_threads)
            loop.call_soon_threadsafe(engine.replace_intent, runtime)

        trainer = PersonalTrainer(
            baseline_tcn, on_model=swap_model,
            on_still_threshold=lambda v: loop.call_soon_threadsafe(engine.apply_auto_still_threshold, v),
            auto=cfg.ml.auto_finetune and not dry_run, min_new_minutes=cfg.ml.finetune_min_new_minutes,
        )
        engine.personal = trainer
        engine.on_auto_chunk = trainer.notify_new_data
        loop.run_in_executor(None, trainer.notify_new_data)  # catch up on data from earlier sessions

    camera = None
    if vision and cfg.vision.enabled:
        from wandpoint.vision.camera import CameraThread

        camera = CameraThread(cfg.vision, on_frame=lambda: loop.call_soon_threadsafe(engine.on_vision_frame))
        engine.vision = camera
    if camera is None and cfg.pointer.mode is PointerMode.WEBCAM_ONLY:
        cfg.pointer.mode = PointerMode.FUSED_NN  # nothing would drive the cursor without a camera

    server = WandServer(
        engine, host=cfg.server.host, https_port=cfg.server.https_port, http_port=cfg.server.http_port,
        cert_dir=Path(cfg.server.cert_dir), frame_provider=camera.jpeg if camera else None,
        status_hz=cfg.server.status_hz, hud_hz=cfg.server.hud_hz,
    )
    await server.start()
    if camera is not None:
        camera.start()
    hotkey = HotkeyWatcher(cfg.pointer.toggle_hotkey, lambda: loop.call_soon_threadsafe(engine.toggle_output))
    hotkey.start()
    print(banner(server), flush=True)
    if dry_run:
        log.warning("DRY RUN: cursor events are recorded, not sent to Windows")
    if open_hud:
        import webbrowser

        webbrowser.open(server.info.hud_url)

    async def heartbeat() -> None:
        while True:
            await asyncio.sleep(5.0)
            if engine.connected:
                snap = engine.hud_snapshot()
                lat = snap["latency"]
                log.info("%s %s | imu %.0f Hz | rtt %.1f ms | pipeline %.2f ms | e2e~%.1f ms | %s",
                         snap["state"], snap["mode"], snap["rates"]["imu_hz"], lat["rtt_ms"],
                         lat["pipeline_ms"]["mean"], lat["e2e_est_ms"], snap["fusion"])

    hb = asyncio.create_task(heartbeat())
    try:
        await asyncio.Event().wait()
    finally:
        hb.cancel()
        hotkey.stop()
        engine.shutdown()
        if camera is not None:
            camera.stop()
        await server.stop()


def default_checkpoints_present() -> bool:
    return (CHECKPOINT_DIR / TCN_FILE).exists() and (CHECKPOINT_DIR / FUSION_FILE).exists()
