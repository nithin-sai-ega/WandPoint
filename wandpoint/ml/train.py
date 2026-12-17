"""Train the baseline checkpoints on synthetic data and export them.

    python -m wandpoint.ml.train            # full baseline (~1-2 min on a laptop CPU)
    python -m wandpoint.ml.train --quick    # smoke-sized run (tests)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from wandpoint import CHECKPOINT_DIR
from wandpoint.ml.features import RATE_SCALE
from wandpoint.ml.models import FusionConfig, FusionPointerNet, IMUIntentTCN, TCNConfig
from wandpoint.ml.synth import SceneParams, synth_fusion_batch, synth_imu_sequence, window_dataset

log = logging.getLogger(__name__)

TCN_FILE = "imu_intent_tcn.pt"
FUSION_FILE = "fusion_pointer.pt"
METRICS_FILE = "metrics.json"


@dataclass
class TrainSettings:
    seed: int = 7
    imu_sequences: int = 240
    imu_seq_seconds: float = 30.0
    imu_train_windows: int = 160_000
    imu_val_windows: int = 12_000
    imu_steps: int = 2600
    imu_batch: int = 256
    fusion_train: int = 200_000
    fusion_val: int = 20_000
    fusion_steps: int = 2200
    fusion_batch: int = 1024
    lr: float = 2e-3

    @classmethod
    def quick(cls) -> "TrainSettings":
        return cls(imu_sequences=16, imu_seq_seconds=12.0, imu_train_windows=6000, imu_val_windows=1500,
                   imu_steps=120, fusion_train=8000, fusion_val=2000, fusion_steps=150)


def _cosine(step: int, total: int, lr: float) -> float:
    warm = max(total // 20, 1)
    if step < warm:
        return lr * (step + 1) / warm
    return lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))


# ---------------------------------------------------------------- IMU TCN
def imu_loss(model_out, omega_t, gate_t, state_t, state_weights):
    omega, gate_logit, state_logits = model_out
    l_om = F.huber_loss(omega, omega_t, delta=0.05)
    l_gate = F.binary_cross_entropy_with_logits(gate_logit.squeeze(1), gate_t, pos_weight=torch.tensor(4.0))
    l_state = F.cross_entropy(state_logits, state_t, weight=state_weights)
    return l_om * 20.0 + l_gate + 0.5 * l_state, (l_om.item(), l_gate.item(), l_state.item())


@torch.no_grad()
def evaluate_tcn(model: IMUIntentTCN, X, om, gt, st, raw) -> dict[str, float]:
    model.eval()
    outs = [model(torch.from_numpy(X[i : i + 4096])) for i in range(0, len(X), 4096)]
    omega = torch.cat([o[0] for o in outs]).numpy()
    gate_p = torch.sigmoid(torch.cat([o[1] for o in outs])).squeeze(1).numpy()
    state_pred = torch.cat([o[2] for o in outs]).argmax(1).numpy()
    err_model = (omega - om) * RATE_SCALE
    err_raw = (raw - om) * RATE_SCALE
    aim = st == 0
    still = aim & (np.abs(om).max(axis=1) * RATE_SCALE < 2.0) & (gt == 0)
    recoil = gt > 0.5
    tp = float(((gate_p > 0.5) & recoil).sum())
    fp = float(((gate_p > 0.5) & ~recoil).sum())
    fn = float(((gate_p <= 0.5) & recoil).sum())
    f1 = 2 * tp / max(2 * tp + fp + fn, 1.0)
    return {
        "omega_rmse_dps": float(np.sqrt((err_model[aim] ** 2).mean())),
        "omega_rmse_raw_dps": float(np.sqrt((err_raw[aim] ** 2).mean())),
        "still_jitter_dps": float(np.sqrt((err_model[still] ** 2).mean())) if still.any() else 0.0,
        "still_jitter_raw_dps": float(np.sqrt((err_raw[still] ** 2).mean())) if still.any() else 0.0,
        "recoil_rmse_dps": float(np.sqrt((err_model[recoil] ** 2).mean())) if recoil.any() else 0.0,
        "recoil_rmse_raw_dps": float(np.sqrt((err_raw[recoil] ** 2).mean())) if recoil.any() else 0.0,
        "gate_f1": f1,
        "state_acc": float((state_pred == st).mean()),
    }


def train_tcn(s: TrainSettings, out_dir: Path) -> dict[str, float]:
    rng = np.random.default_rng(s.seed)
    t0 = time.perf_counter()
    seqs = [synth_imu_sequence(rng, s.imu_seq_seconds) for _ in range(s.imu_sequences)]
    n_val_seq = max(2, len(seqs) // 10)
    train_seqs, val_seqs = seqs[n_val_seq:], seqs[:n_val_seq]
    cfg = TCNConfig()
    Xtr, omtr, gttr, sttr, _ = window_dataset(train_seqs, cfg.window, rng, s.imu_train_windows)
    Xva, omva, gtva, stva, rawva = window_dataset(val_seqs, cfg.window, rng, s.imu_val_windows)
    log.info("IMU synthetic data: %d sequences, %d windows (%.1fs)", len(seqs), len(Xtr), time.perf_counter() - t0)

    counts = np.bincount(sttr, minlength=cfg.n_states).astype(np.float64) + 1.0
    state_w = torch.tensor((counts.sum() / counts) ** 0.5, dtype=torch.float32)
    state_w /= state_w.mean()

    model = IMUIntentTCN(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=s.lr, weight_decay=1e-4)
    Xt, omt, gtt, stt = map(torch.from_numpy, (Xtr, omtr, gttr, sttr))
    for step in range(s.imu_steps):
        model.train()
        for g in opt.param_groups:
            g["lr"] = _cosine(step, s.imu_steps, s.lr)
        idx = torch.randint(0, len(Xt), (s.imu_batch,))
        x = Xt[idx]
        # Augmentation: small feature noise for robustness to sensor quantisation.
        x = x + torch.randn_like(x) * 0.003
        loss, parts = imu_loss(model(x), omt[idx], gtt[idx], stt[idx], state_w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 500 == 0 or step == s.imu_steps - 1:
            log.info("tcn step %4d loss %.4f (omega %.4f gate %.3f state %.3f)", step, loss.item(), *parts)
    metrics = evaluate_tcn(model, Xva, omva, gtva, stva, rawva)
    metrics["train_seconds"] = time.perf_counter() - t0
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict(), "metrics": metrics}, out_dir / TCN_FILE)
    log.info("IMU TCN metrics: %s", json.dumps({k: round(v, 3) for k, v in metrics.items()}))
    return metrics


# ------------------------------------------------------- fusion pointer
def fusion_loss(model: FusionPointerNet, x, parallax_t, drift_t):
    parallax, drift, logvar = model.forward_raw(x)
    c = x[:, 7:8]
    l_par = (c * (parallax - parallax_t) ** 2).mean() * 100.0
    l_drift = (0.5 * (logvar + (drift - drift_t) ** 2 / logvar.exp())).mean()
    return l_par + 0.05 * l_drift, (l_par.item(), l_drift.item())


@torch.no_grad()
def evaluate_fusion(model: FusionPointerNet, batch) -> dict[str, float]:
    model.eval()
    x = torch.from_numpy(batch.x)
    parallax, drift, logvar = model(x)
    conf = 1.0 / (1.0 + logvar.exp() / (0.02**2))
    corrected = batch.u_imu + parallax.numpy() + drift.numpy() * conf.numpy()
    err_imu = np.linalg.norm(batch.target - batch.u_imu, axis=1)
    err_fused = np.linalg.norm(batch.target - corrected, axis=1)
    vis = batch.x[:, 7] > 0.5
    return {
        "uv_err_imu": float(err_imu.mean()),
        "uv_err_fused": float(err_fused.mean()),
        "uv_err_imu_vis": float(err_imu[vis].mean()),
        "uv_err_fused_vis": float(err_fused[vis].mean()),
        "uv_err_fused_novis": float(err_fused[~vis].mean()),
        "uv_err_imu_novis": float(err_imu[~vis].mean()),
    }


def train_fusion(
    s: TrainSettings, out_dir: Path, scene: SceneParams | None = None,
    init: FusionPointerNet | None = None, steps: int | None = None, quiet: bool = False,
) -> tuple[FusionPointerNet, dict[str, float]]:
    rng = np.random.default_rng(s.seed + 1)
    t0 = time.perf_counter()
    tr = synth_fusion_batch(rng, s.fusion_train, scene)
    va = synth_fusion_batch(rng, s.fusion_val, scene)
    model = init if init is not None else FusionPointerNet(FusionConfig())
    total = steps if steps is not None else s.fusion_steps
    lr = s.lr if init is None else s.lr * 0.25
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    x, par, dr = map(torch.from_numpy, (tr.x, tr.parallax, tr.drift))
    for step in range(total):
        model.train()
        for g in opt.param_groups:
            g["lr"] = _cosine(step, total, lr)
        idx = torch.randint(0, len(x), (s.fusion_batch,))
        loss, parts = fusion_loss(model, x[idx], par[idx], dr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if not quiet and (step % 500 == 0 or step == total - 1):
            log.info("fusion step %4d loss %.4f (parallax %.4f drift %.3f)", step, loss.item(), *parts)
    metrics = evaluate_fusion(model, va)
    metrics["train_seconds"] = time.perf_counter() - t0
    if out_dir is not None:
        torch.save(
            {"config": model.cfg.to_dict(), "state_dict": model.state_dict(), "metrics": metrics},
            out_dir / FUSION_FILE,
        )
    if not quiet:
        log.info("fusion metrics: %s", json.dumps({k: round(v, 4) for k, v in metrics.items()}))
    return model, metrics


# --------------------------------------------------------------- export
def export_tcn_onnx(checkpoint: Path, dest: Path | None = None) -> Path:
    """Export one TCN checkpoint to ONNX next to it (or to ``dest``)."""
    from wandpoint.ml.inference import load_tcn

    tcn = load_tcn(checkpoint)
    x = torch.zeros(1, tcn.cfg.window, tcn.cfg.n_features)
    p = dest or checkpoint.with_suffix(".onnx")
    torch.onnx.export(tcn, (x,), str(p), input_names=["x"], output_names=["omega", "gate_logit", "state_logits"],
                      dynamo=True, external_data=False, verbose=False)
    return p


def export_onnx(out_dir: Path) -> list[Path]:
    """Export both checkpoints to ONNX (requires the optional onnx/onnxscript packages)."""
    from wandpoint.ml.inference import load_fusion, load_tcn

    paths = [export_tcn_onnx(out_dir / TCN_FILE)]
    fus = load_fusion(out_dir / FUSION_FILE)
    xf = torch.zeros(1, fus.cfg.n_features)
    p = out_dir / "fusion_pointer.onnx"
    torch.onnx.export(fus, (xf,), str(p), input_names=["x"], output_names=["parallax", "drift", "logvar"],
                      dynamo=True, external_data=False)
    paths.append(p)
    return paths


def train_all(out_dir: Path = CHECKPOINT_DIR, quick: bool = False, onnx: bool = True) -> dict[str, dict[str, float]]:
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    out_dir.mkdir(parents=True, exist_ok=True)
    s = TrainSettings.quick() if quick else TrainSettings()
    torch.manual_seed(s.seed)
    metrics = {"imu_intent_tcn": train_tcn(s, out_dir)}
    _, metrics["fusion_pointer"] = train_fusion(s, out_dir)
    if onnx:
        try:
            exported = export_onnx(out_dir)
            metrics["onnx"] = {"files": [p.name for p in exported]}  # type: ignore[dict-item]
        except ImportError as exc:
            log.warning("ONNX export skipped (%s); install the 'onnx' extra", exc)
    (out_dir / METRICS_FILE).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Train WandPoint baseline models on synthetic data")
    ap.add_argument("--quick", action="store_true", help="small smoke-test run")
    ap.add_argument("--out", type=Path, default=CHECKPOINT_DIR)
    ap.add_argument("--no-onnx", action="store_true")
    args = ap.parse_args()
    from wandpoint.logging_setup import setup_logging

    setup_logging()
    train_all(args.out, quick=args.quick, onnx=not args.no_onnx)


if __name__ == "__main__":
    main()
