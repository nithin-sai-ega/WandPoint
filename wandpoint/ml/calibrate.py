"""9-point calibration: sample collection, ridge fitting and fast fusion-net adaptation."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from wandpoint import STATE_DIR
from wandpoint.ml.models import FusionPointerNet
from wandpoint.ml.synth import scene_from_monitor
from wandpoint.ml.train import TrainSettings, train_fusion
from wandpoint.pointer import CamMapping, RayMapping, ray_poly_features

log = logging.getLogger(__name__)

PROFILE_PATH = STATE_DIR / "calibration.json"
ADAPTED_FUSION_PATH = STATE_DIR / "fusion_adapted.pt"

# Center first so the reference ray is established before the corners.
TARGETS_UV: tuple[tuple[float, float], ...] = (
    (0.5, 0.5), (0.1, 0.1), (0.5, 0.1), (0.9, 0.1), (0.9, 0.5), (0.9, 0.9), (0.5, 0.9), (0.1, 0.9), (0.1, 0.5),
)


@dataclass
class CalibrationSample:
    target_u: float
    target_v: float
    yaw: float  # absolute wand ray (deg, unwrapped) averaged just before the tap
    pitch: float
    hand: tuple[float, float, float, float] | None  # x, y, s, conf
    face: tuple[float, float, float, float] | None
    n_frames: int
    spread_deg: float  # aiming steadiness during the averaging window


@dataclass
class CalibrationProfile:
    ray_mapping: RayMapping
    cam_mapping: CamMapping
    ref_ray: tuple[float, float]
    hand_ref: tuple[float, float, float] | None
    face_ref: tuple[float, float, float] | None
    monitor: str
    created: float = field(default_factory=time.time)
    report: dict[str, float] = field(default_factory=dict)
    fusion_checkpoint: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "ray_mapping": self.ray_mapping.to_dict(),
            "cam_mapping": self.cam_mapping.to_dict(),
            "ref_ray": list(self.ref_ray),
            "hand_ref": None if self.hand_ref is None else list(self.hand_ref),
            "face_ref": None if self.face_ref is None else list(self.face_ref),
            "monitor": self.monitor,
            "created": self.created,
            "report": self.report,
            "fusion_checkpoint": self.fusion_checkpoint,
        }

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> "CalibrationProfile":
        hr, fr = d.get("hand_ref"), d.get("face_ref")
        return cls(
            ray_mapping=RayMapping.from_dict(d["ray_mapping"]),  # type: ignore[arg-type]
            cam_mapping=CamMapping.from_dict(d["cam_mapping"]),  # type: ignore[arg-type]
            ref_ray=tuple(d["ref_ray"]),  # type: ignore[arg-type]
            hand_ref=None if hr is None else tuple(hr),  # type: ignore[arg-type]
            face_ref=None if fr is None else tuple(fr),  # type: ignore[arg-type]
            monitor=str(d.get("monitor", "")),
            created=float(d.get("created", 0.0)),  # type: ignore[arg-type]
            report=dict(d.get("report", {})),  # type: ignore[arg-type]
            fusion_checkpoint=d.get("fusion_checkpoint"),  # type: ignore[arg-type]
        )

    def save(self, path: Path = PROFILE_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path = PROFILE_PATH) -> "CalibrationProfile | None":
        if not path.exists():
            return None
        try:
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (KeyError, ValueError, TypeError) as exc:
            log.error("calibration profile %s unreadable (%s)", path, exc)
            return None


def ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float, penalize_last: bool = False) -> tuple[np.ndarray, float]:
    """Ridge regression (intercept = last column, unpenalised) and its exact LOO RMSE."""
    reg = np.eye(X.shape[1]) * lam
    if not penalize_last:
        reg[-1, -1] = 0.0
    A = X.T @ X + reg
    coef = np.linalg.solve(A, X.T @ Y)
    H = X @ np.linalg.solve(A, X.T)
    resid = Y - X @ coef
    loo = resid / np.clip(1.0 - np.diag(H), 1e-3, None)[:, None]
    return coef, float(np.sqrt((loo**2).sum(axis=1).mean()))


def fit_ray_mapping(samples: list[CalibrationSample], ref: tuple[float, float]) -> tuple[RayMapping, dict[str, float]]:
    dy = np.array([s.yaw - ref[0] for s in samples])
    dp = np.array([s.pitch - ref[1] for s in samples])
    Y = np.array([[s.target_u, s.target_v] for s in samples])
    best: tuple[float, int, float, np.ndarray] | None = None
    for degree in (1, 2):
        X = ray_poly_features(dy, dp, degree)
        for lam in (1e-4, 1e-3, 1e-2, 3e-2):
            coef, loo = ridge_fit(X, Y, lam)
            # Prefer the simpler model unless the quadratic one is clearly better.
            score = loo * (1.0 if degree == 1 else 1.15)
            if best is None or score < best[0]:
                best = (score, degree, lam, coef)
    assert best is not None
    _, degree, lam, coef = best
    X = ray_poly_features(dy, dp, degree)
    fit_err = np.linalg.norm(X @ coef - Y, axis=1)
    span_x = float(np.ptp(dy)) / 0.8 if np.ptp(dy) > 1e-6 else 40.0
    span_y = float(np.ptp(dp)) / 0.8 if np.ptp(dp) > 1e-6 else 24.0
    mapping = RayMapping(h_span_deg=span_x, v_span_deg=span_y, coef=coef, degree=degree)
    _, loo = ridge_fit(X, Y, lam)
    return mapping, {
        "ray_degree": float(degree), "ray_lambda": lam,
        "ray_fit_err_uv": float(fit_err.mean()), "ray_loo_err_uv": loo,
        "h_span_deg": span_x, "v_span_deg": span_y,
    }


def fit_cam_mapping(samples: list[CalibrationSample], hand_ref: tuple[float, float, float]) -> tuple[CamMapping, dict[str, float]]:
    rows = [(s.hand[0] - hand_ref[0], s.hand[1] - hand_ref[1], s.hand[2] - hand_ref[2], 1.0)
            for s in samples if s.hand is not None and s.hand[3] > 0.3]
    targets = [(s.target_u, s.target_v) for s in samples if s.hand is not None and s.hand[3] > 0.3]
    if len(rows) < 5:
        return CamMapping(), {"cam_points": float(len(rows))}
    X, Y = np.asarray(rows), np.asarray(targets)
    coef, loo = ridge_fit(X, Y, 1e-2)
    return CamMapping(coef=coef), {"cam_points": float(len(rows)), "cam_loo_err_uv": loo}


def _mean_anchor(samples: list[CalibrationSample], attr: str) -> tuple[float, float, float] | None:
    vals = [getattr(s, attr) for s in samples if getattr(s, attr) is not None and getattr(s, attr)[3] > 0.3]
    if len(vals) < 3:
        return None
    arr = np.asarray(vals)[:, :3]
    return tuple(float(v) for v in arr.mean(axis=0))  # type: ignore[return-value]


def adapt_fusion(
    base: FusionPointerNet, width_mm: float, height_mm: float, hand_z_mm: float | None, budget_s: float = 2.0
) -> tuple[FusionPointerNet, dict[str, float]]:
    """Few-shot domain adaptation: fine-tune on synthetic scenes matching this user's monitor geometry."""
    t0 = time.perf_counter()
    model = FusionPointerNet(base.cfg)
    model.load_state_dict(base.state_dict())
    scene = scene_from_monitor(width_mm, height_mm, hand_z_mm)
    s = TrainSettings(fusion_train=24_000, fusion_val=4_000, fusion_batch=512)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    steps = 160 if budget_s >= 1.5 else 80
    model, metrics = train_fusion(s, None, scene=scene, init=model, steps=steps, quiet=True)  # type: ignore[arg-type]
    metrics["adapt_seconds"] = time.perf_counter() - t0
    return model, metrics


def fit_calibration(
    samples: list[CalibrationSample], monitor: str, width_mm: float, height_mm: float,
    base_fusion: FusionPointerNet | None = None,
) -> CalibrationProfile:
    if len(samples) < 5:
        raise ValueError("need at least 5 calibration points")
    center = min(samples, key=lambda s: (s.target_u - 0.5) ** 2 + (s.target_v - 0.5) ** 2)
    ref = (center.yaw, center.pitch)
    ray_map, report = fit_ray_mapping(samples, ref)
    hand_ref = _mean_anchor(samples, "hand")
    face_ref = _mean_anchor(samples, "face")
    cam_map = CamMapping()
    if hand_ref is not None:
        cam_map, cam_report = fit_cam_mapping(samples, hand_ref)
        report.update(cam_report)
    report["mean_spread_deg"] = float(np.mean([s.spread_deg for s in samples]))
    report["points"] = float(len(samples))
    profile = CalibrationProfile(ray_map, cam_map, ref, hand_ref, face_ref, monitor, report=report)
    if base_fusion is not None:
        hand_z = (90.0 / hand_ref[2]) if hand_ref is not None and hand_ref[2] > 1e-3 else None
        adapted, m = adapt_fusion(base_fusion, width_mm, height_mm, hand_z)
        ADAPTED_FUSION_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": adapted.cfg.to_dict(), "state_dict": adapted.state_dict(), "metrics": m},
                   ADAPTED_FUSION_PATH)
        profile.fusion_checkpoint = str(ADAPTED_FUSION_PATH)
        report.update({f"fusion_{k}": v for k, v in m.items()})
    log.info("calibration fitted: %s", {k: round(v, 4) for k, v in report.items()})
    return profile


class CalibrationSession:
    """Tracks progress through the 9 targets; the engine feeds it averaged samples on each tap."""

    def __init__(self, targets: tuple[tuple[float, float], ...] = TARGETS_UV) -> None:
        self.targets = targets
        self.samples: list[CalibrationSample] = []
        self.started = time.perf_counter()
        self.result: CalibrationProfile | None = None
        self.error: str | None = None
        self.cancelled = False
        self.hint: str | None = None  # shown in the HUD when a tap was rejected

    @property
    def index(self) -> int:
        return len(self.samples)

    @property
    def done(self) -> bool:
        return self.index >= len(self.targets)

    @property
    def current_target(self) -> tuple[float, float] | None:
        return None if self.done else self.targets[self.index]

    def add(self, sample: CalibrationSample) -> None:
        if not self.done:
            self.samples.append(sample)

    def status(self) -> dict[str, object]:
        return {
            "active": not self.cancelled and self.result is None and self.error is None,
            "index": self.index,
            "total": len(self.targets),
            "target": self.current_target,
            "error": self.error,
            "hint": self.hint,
            "report": None if self.result is None else self.result.report,
            "elapsed_s": time.perf_counter() - self.started,
        }


def sample_to_dict(s: CalibrationSample) -> dict[str, object]:
    return asdict(s)
