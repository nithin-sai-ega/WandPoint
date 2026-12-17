"""Low-latency streaming inference wrappers (PyTorch eager or ONNX Runtime)."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from wandpoint.ml.features import N_STATES, RATE_SCALE
from wandpoint.ml.models import FusionConfig, FusionPointerNet, IMUIntentTCN, TCNConfig

log = logging.getLogger(__name__)


def load_tcn(path: Path) -> IMUIntentTCN:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = IMUIntentTCN(TCNConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def load_fusion(path: Path) -> FusionPointerNet:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = FusionPointerNet(FusionConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@dataclass(slots=True)
class IntentOutput:
    yaw_rate: float  # deg/s
    pitch_rate: float  # deg/s
    gate: float  # recoil gate in [0, 1]
    state_probs: tuple[float, ...]
    infer_ms: float


@dataclass(slots=True)
class FusionOutput:
    parallax: tuple[float, float]
    drift: tuple[float, float]
    drift_logvar: tuple[float, float]
    infer_ms: float


class _OrtSession:
    def __init__(self, path: Path) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name

    def __call__(self, x: np.ndarray) -> list[np.ndarray]:
        return self.sess.run(None, {self.input: x})


def _pick_runtime(requested: str, onnx_path: Path) -> str:
    if requested == "torch":
        return "torch"
    if onnx_path.exists():
        try:
            import onnxruntime  # noqa: F401

            return "onnx"
        except ImportError:
            if requested == "onnx":
                log.warning("onnxruntime not installed; falling back to torch")
    return "torch"


class IntentRuntime:
    """Keeps the sliding window and runs the TCN once per IMU frame."""

    def __init__(self, checkpoint: Path, runtime: str = "auto", threads: int = 1) -> None:
        torch.set_num_threads(max(1, threads))
        self.model = load_tcn(checkpoint)
        self.window = self.model.cfg.window
        self.n_features = self.model.cfg.n_features
        self.buf = np.zeros((1, self.window, self.n_features), dtype=np.float32)
        self.filled = 0
        self.runtime = _pick_runtime(runtime, checkpoint.with_suffix(".onnx"))
        self._ort = _OrtSession(checkpoint.with_suffix(".onnx")) if self.runtime == "onnx" else None
        self.checkpoint = checkpoint
        self.source = "personal" if checkpoint.parent.name == "models" else "baseline"
        log.info("IMU intent TCN loaded from %s (%s, %s runtime, window %d)", checkpoint.name, self.source,
                 self.runtime, self.window)

    def reset(self) -> None:
        self.filled = 0

    def step(self, feat: np.ndarray) -> IntentOutput:
        t0 = time.perf_counter()
        if self.filled == 0:
            self.buf[0, :] = feat  # pad history with the first frame
        else:
            self.buf[0, :-1] = self.buf[0, 1:]
            self.buf[0, -1] = feat
        self.filled = min(self.filled + 1, self.window)
        if self._ort is not None:
            omega, gate_logit, state_logits = self._ort(self.buf)
        else:
            with torch.inference_mode():
                o, g, s = self.model(torch.from_numpy(self.buf))
            omega, gate_logit, state_logits = o.numpy(), g.numpy(), s.numpy()
        logits = state_logits[0].astype(np.float64)
        e = np.exp(logits - logits.max())
        probs = tuple(float(v) for v in e / e.sum())
        gate = 1.0 / (1.0 + math.exp(-float(gate_logit[0, 0])))
        return IntentOutput(
            float(omega[0, 0]) * RATE_SCALE, float(omega[0, 1]) * RATE_SCALE, gate, probs,
            (time.perf_counter() - t0) * 1000.0,
        )


class FusionRuntime:
    def __init__(self, checkpoint: Path, runtime: str = "auto", threads: int = 1) -> None:
        torch.set_num_threads(max(1, threads))
        self.model = load_fusion(checkpoint)
        self.checkpoint = checkpoint
        self.runtime = _pick_runtime(runtime, checkpoint.with_suffix(".onnx"))
        self._ort = _OrtSession(checkpoint.with_suffix(".onnx")) if self.runtime == "onnx" else None
        log.info("fusion pointer net loaded from %s (%s runtime)", checkpoint.name, self.runtime)

    def replace_model(self, model: FusionPointerNet) -> None:
        """Swap in a calibration-adapted model (eager torch; ONNX file is the baseline)."""
        model.eval()
        self.model = model
        self._ort = None
        self.runtime = "torch"

    def step(self, feat: np.ndarray) -> FusionOutput:
        t0 = time.perf_counter()
        x = feat.reshape(1, -1).astype(np.float32)
        if self._ort is not None:
            par, dr, lv = self._ort(x)
        else:
            with torch.inference_mode():
                p, d, v = self.model(torch.from_numpy(x))
            par, dr, lv = p.numpy(), d.numpy(), v.numpy()
        return FusionOutput(
            (float(par[0, 0]), float(par[0, 1])), (float(dr[0, 0]), float(dr[0, 1])),
            (float(lv[0, 0]), float(lv[0, 1])), (time.perf_counter() - t0) * 1000.0,
        )


DEFAULT_STATE_PROBS = tuple([1.0] + [0.0] * (N_STATES - 1))
