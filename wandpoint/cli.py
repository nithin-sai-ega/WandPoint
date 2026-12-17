"""Command-line entry point: ``python -m wandpoint <command>`` (or ``wandpoint <command>``)."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from wandpoint.config import PointerMode, load_config
from wandpoint.logging_setup import setup_logging

log = logging.getLogger("wandpoint")


def cmd_run(args: argparse.Namespace) -> int:
    from wandpoint.app import default_checkpoints_present, run_app

    cfg = load_config()
    if args.mode:
        cfg.pointer.mode = PointerMode(args.mode)
    if args.https_port:
        cfg.server.https_port = args.https_port
    if args.http_port:
        cfg.server.http_port = args.http_port
    if not default_checkpoints_present() and not args.no_train:
        log.info("no baseline checkpoints yet - training them on synthetic data (one time, ~1-2 min)")
        from wandpoint.ml.train import train_all

        train_all()
    try:
        asyncio.run(run_app(cfg, dry_run=args.dry_run, vision=not args.no_vision, open_hud=not args.no_browser))
    except KeyboardInterrupt:
        log.info("bye")
    return 0


def cmd_certs(args: argparse.Namespace) -> int:
    from wandpoint.server.certs import CertPaths, ensure_server_cert
    from wandpoint.server.netinfo import all_lan_ips, hostname
    from wandpoint.server.qr import terminal_qr

    cfg = load_config()
    paths = CertPaths(Path(cfg.server.cert_dir))
    ips = all_lan_ips()
    issued = ensure_server_cert(paths, ips, [hostname(), f"{hostname()}.local"])
    ip = ips[0] if ips else "127.0.0.1"
    setup = f"http://{ip}:{cfg.server.http_port}/"
    print(f"CA certificate : {paths.ca_der}")
    print(f"server cert    : {paths.leaf_cert} ({'issued' if issued else 'up to date'}) for {', '.join(ips)}")
    print(f"setup page     : {setup}")
    print(f"touch deck     : https://{ip}:{cfg.server.https_port}/")
    print(terminal_qr(setup))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from wandpoint.ml.train import train_all

    metrics = train_all(Path(args.out), quick=args.quick, onnx=not args.no_onnx)
    print(json.dumps(metrics, indent=2))
    return 0


def cmd_finetune(args: argparse.Namespace) -> int:
    import torch

    from wandpoint.app import checkpoint_dir
    from wandpoint.config import load_config
    from wandpoint.ml.personal import PERSONAL_DIR, STATUS_FILE, finetune, personal_tcn_path, recording_files

    cfg = load_config()
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    personal = personal_tcn_path()
    base = personal if personal.exists() else checkpoint_dir(cfg) / "imu_intent_tcn.pt"
    files = recording_files()
    print(f"fine-tuning {base.name} ({'personal' if personal.exists() else 'baseline'}) on {len(files)} recording(s)...")
    rep = finetune(base, files, PERSONAL_DIR)
    PERSONAL_DIR.mkdir(parents=True, exist_ok=True)
    STATUS_FILE.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
    print(f"{rep.reason}  ({rep.minutes:.1f} min of aiming, {rep.clicks} clicks, {rep.seconds:.0f} s)")
    if rep.before:
        for k in ("omega_rmse_dps", "recoil_rmse_dps", "still_rms_dps", "gate_f1"):
            print(f"  {k:16s} {rep.before[k]:7.3f} -> {rep.after[k]:7.3f}")
    if rep.still_threshold_dps is not None:
        print(f"  your hover speed suggests a stillness threshold of {rep.still_threshold_dps:.2f} deg/s")
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    from wandpoint.app import checkpoint_dir
    from wandpoint.config import load_config
    from wandpoint.ml.personal import PersonalTrainer, personal_tcn_path, recording_files

    cfg = load_config()
    tr = PersonalTrainer(checkpoint_dir(cfg) / "imu_intent_tcn.pt", on_model=lambda p: None)
    if args.revert:
        res = tr.revert()
        print("reverted to the baseline model" if res["ok"] else res["error"])
        return 0 if res["ok"] else 1
    st = tr.status()
    print(f"intent model in use: {'personal (' + str(personal_tcn_path()) + ')' if st['active'] else 'baseline'}")
    print(f"recordings: {len(recording_files())} file(s); new since last training: {tr.new_minutes():.1f} min")
    if st["last_reason"]:
        print(f"last training: {st['last_reason']}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    from wandpoint.bench import run_all

    for r in run_all():
        print(r.row())
    return 0


def cmd_monitors(args: argparse.Namespace) -> int:
    from wandpoint.desktop.monitors import enumerate_monitors, select_target, virtual_screen

    cfg = load_config()
    mons = enumerate_monitors()
    for m in mons:
        print(m.describe())
    print(f"virtual desktop: {virtual_screen()}")
    print(f"target ({cfg.pointer.target_monitor}): {select_target(mons, cfg.pointer.target_monitor)}")
    return 0


def cmd_cameras(args: argparse.Namespace) -> int:
    from wandpoint.vision.camera import list_cameras, resolve_camera

    cfg = load_config()
    for i, n in enumerate(list_cameras()):
        print(f"[{i}] {n}")
    print(f"selected: {resolve_camera(cfg.vision)}")
    return 0


def cmd_camera_preview(args: argparse.Namespace) -> int:
    from wandpoint.vision.camera import preview

    preview(load_config().vision, args.seconds)
    return 0


def cmd_simulate_phone(args: argparse.Namespace) -> int:
    from wandpoint.server.certs import CertPaths, client_ssl_context
    from wandpoint.sim import run_simulated_phone

    cfg = load_config()
    ctx = client_ssl_context(CertPaths(Path(cfg.server.cert_dir)))
    url = f"wss://127.0.0.1:{cfg.server.https_port}/ws"
    print(asyncio.run(run_simulated_phone(url, ctx, args.seconds)))
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    from wandpoint.replay import replay

    print(json.dumps(replay(Path(args.file)), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="wandpoint", description="iPhone + webcam visual-inertial air mouse")
    ap.add_argument("--log-level", default="INFO")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="start the server, engine, webcam and HUD")
    p.add_argument("--dry-run", action="store_true", help="never move the real cursor (records events instead)")
    p.add_argument("--no-vision", action="store_true", help="do not open the webcam")
    p.add_argument("--no-browser", action="store_true", help="do not open the HUD in a browser")
    p.add_argument("--no-train", action="store_true", help="do not auto-train missing checkpoints")
    p.add_argument("--mode", choices=[m.value for m in PointerMode])
    p.add_argument("--https-port", type=int)
    p.add_argument("--http-port", type=int)
    p.set_defaults(fn=cmd_run)

    sub.add_parser("certs", help="create/refresh TLS certificates and print the QR code").set_defaults(fn=cmd_certs)

    p = sub.add_parser("train", help="train baseline checkpoints on synthetic data")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--no-onnx", action="store_true")
    p.add_argument("--out", default="checkpoints")
    p.set_defaults(fn=cmd_train)

    sub.add_parser("finetune", help="fine-tune the intent model on your recorded everyday use").set_defaults(
        fn=cmd_finetune)
    p = sub.add_parser("models", help="show which intent model is in use (or --revert to the baseline)")
    p.add_argument("--revert", action="store_true", help="drop the personal model and use the baseline")
    p.set_defaults(fn=cmd_models)
    sub.add_parser("bench", help="latency benchmarks").set_defaults(fn=cmd_bench)
    sub.add_parser("monitors", help="list monitors and the selected target").set_defaults(fn=cmd_monitors)
    sub.add_parser("cameras", help="list cameras and the selected one").set_defaults(fn=cmd_cameras)

    p = sub.add_parser("camera-preview", help="live webcam tracking window (q to quit)")
    p.add_argument("--seconds", type=float, default=0.0)
    p.set_defaults(fn=cmd_camera_preview)

    p = sub.add_parser("simulate-phone", help="stream a scripted synthetic phone to a running server")
    p.add_argument("--seconds", type=float, default=12.0)
    p.set_defaults(fn=cmd_simulate_phone)

    p = sub.add_parser("replay", help="replay a recorded .npz session through the engine")
    p.add_argument("file")
    p.set_defaults(fn=cmd_replay)
    return ap


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        # Windows consoles default to cp1252; the terminal QR code needs UTF-8 block characters.
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
