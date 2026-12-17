"""Milestone 4: models, synthetic data, training and inference."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest
import torch

from wandpoint.ml.features import N_FUSION_FEATURES, N_IMU_FEATURES, RATE_SCALE
from wandpoint.ml.inference import FusionRuntime, IntentRuntime, load_tcn
from wandpoint.ml.models import FusionPointerNet, IMUIntentTCN
from wandpoint.ml.synth import synth_fusion_batch, synth_imu_sequence, window_dataset
from wandpoint.ml.train import FUSION_FILE, METRICS_FILE, TCN_FILE, train_all

from conftest import needs_checkpoints


def test_tcn_shapes_and_receptive_field():
    m = IMUIntentTCN().eval()
    x = torch.randn(4, 24, N_IMU_FEATURES)
    om, gate, st = m(x)
    assert om.shape == (4, 2) and gate.shape == (4, 1) and st.shape == (4, 3)
    assert m.receptive_field >= 24


def test_tcn_is_causal():
    """Changing older frames may change the output; the output must depend only on the past."""
    m = IMUIntentTCN().eval()
    x = torch.randn(1, 30, N_IMU_FEATURES)
    with torch.no_grad():
        a = m(x[:, :24])[0]
        y = x.clone()
        y[:, 24:] = 99.0  # future frames beyond the window end
        b = m(y[:, :24])[0]
    assert torch.allclose(a, b)


def test_fusion_net_vision_gating():
    m = FusionPointerNet().eval()
    x = torch.randn(8, N_FUSION_FEATURES)
    x[:, 7] = 0.0  # no vision confidence
    with torch.no_grad():
        par, drift, logvar = m(x)
    assert torch.all(par == 0.0)
    assert drift.shape == (8, 2) and torch.all(logvar <= 2.0)


def test_synthetic_imu_sequence_contents():
    rng = np.random.default_rng(0)
    seqs = [synth_imu_sequence(rng, 20.0) for _ in range(6)]
    s = seqs[0]
    assert s.features.shape[1] == N_IMU_FEATURES and len(s.features) > 900
    assert np.isfinite(s.features).all()
    gates = np.concatenate([q.gate for q in seqs])
    states = np.concatenate([q.state for q in seqs])
    assert 0.0 < gates.mean() < 0.2  # recoil windows exist but are rare
    assert set(np.unique(states)) <= {0, 1, 2}
    onsets = np.concatenate([q.features[:, 11] for q in seqs])
    assert onsets.sum() > 3
    # Recoil makes raw rates far worse than the intended target during gate windows.
    g = gates > 0
    raw = np.concatenate([q.raw_omega for q in seqs])[g]
    tgt = np.concatenate([q.omega for q in seqs])[g]
    assert np.abs(raw - tgt).mean() * RATE_SCALE > 5.0
    X, om, gt, st, rw = window_dataset(seqs, 24, rng, 500)
    assert X.shape == (500, 24, N_IMU_FEATURES)


def test_synthetic_fusion_decomposition():
    b = synth_fusion_batch(np.random.default_rng(1), 2000)
    assert np.allclose(b.parallax + b.drift, b.total, atol=1e-5)
    assert b.x.shape == (2000, N_FUSION_FEATURES)
    assert np.isfinite(b.x).all()
    inside = (b.target >= 0) & (b.target <= 1)
    assert inside.all()


@pytest.mark.slow
def test_quick_training_learns(tmp_path):
    metrics = train_all(tmp_path, quick=True, onnx=False)
    assert (tmp_path / TCN_FILE).exists() and (tmp_path / FUSION_FILE).exists()
    assert json.loads((tmp_path / METRICS_FILE).read_text())
    tcn = metrics["imu_intent_tcn"]
    assert tcn["state_acc"] > 0.8
    fus = metrics["fusion_pointer"]
    assert fus["uv_err_fused_vis"] < fus["uv_err_imu_vis"]


@needs_checkpoints
def test_baseline_checkpoint_quality(ckpt_dir):
    m = json.loads((ckpt_dir / METRICS_FILE).read_text())
    tcn = m["imu_intent_tcn"]
    assert tcn["omega_rmse_dps"] < 0.5 * tcn["omega_rmse_raw_dps"]
    assert tcn["recoil_rmse_dps"] < 0.25 * tcn["recoil_rmse_raw_dps"]
    assert tcn["gate_f1"] > 0.9 and tcn["state_acc"] > 0.95
    fus = m["fusion_pointer"]
    assert fus["uv_err_fused_vis"] < 0.8 * fus["uv_err_imu_vis"]
    assert fus["uv_err_fused_novis"] <= fus["uv_err_imu_novis"] * 1.05  # degrades gracefully


@needs_checkpoints
def test_streaming_runtime_matches_batch_model(ckpt_dir):
    rt = IntentRuntime(ckpt_dir / TCN_FILE, runtime="torch")
    model = load_tcn(ckpt_dir / TCN_FILE)
    seq = synth_imu_sequence(np.random.default_rng(5), 3.0).features
    out = None
    for f in seq[:40]:
        out = rt.step(f)
    with torch.no_grad():
        om, g, _ = model(torch.from_numpy(seq[16:40][None]))
    assert out.yaw_rate == pytest.approx(float(om[0, 0]) * RATE_SCALE, abs=1e-3)
    assert out.gate == pytest.approx(float(torch.sigmoid(g[0, 0])), abs=1e-5)


@needs_checkpoints
def test_onnx_parity_and_latency(ckpt_dir):
    pytest.importorskip("onnxruntime")
    if not (ckpt_dir / "imu_intent_tcn.onnx").exists():
        pytest.skip("ONNX export missing")
    a = IntentRuntime(ckpt_dir / TCN_FILE, runtime="torch")
    b = IntentRuntime(ckpt_dir / TCN_FILE, runtime="onnx")
    assert b.runtime == "onnx"
    seq = synth_imu_sequence(np.random.default_rng(9), 2.0).features
    times = []
    for f in seq[:100]:
        oa = a.step(f)
        t0 = time.perf_counter()
        ob = b.step(f)
        times.append(time.perf_counter() - t0)
        assert ob.yaw_rate == pytest.approx(oa.yaw_rate, abs=1e-2)
        assert ob.gate == pytest.approx(oa.gate, abs=1e-4)
    assert np.median(times) * 1000 < 2.0  # < 2 ms CPU inference budget
    fa = FusionRuntime(ckpt_dir / FUSION_FILE, runtime="torch")
    fb = FusionRuntime(ckpt_dir / FUSION_FILE, runtime="onnx")
    x = np.random.default_rng(2).normal(0, 0.3, N_FUSION_FEATURES).astype(np.float32)
    assert fb.step(x).parallax == pytest.approx(fa.step(x).parallax, abs=1e-5)


@needs_checkpoints
def test_torch_inference_latency_budget(ckpt_dir):
    rt = IntentRuntime(ckpt_dir / TCN_FILE, runtime="torch")
    seq = synth_imu_sequence(np.random.default_rng(3), 3.0).features
    ms = [rt.step(f).infer_ms for f in seq[:150]][20:]
    assert np.median(ms) < 2.0
