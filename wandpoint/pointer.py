"""Ray -> screen mappings and anchored pointer channels."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

POLY_SCALE = 30.0  # degrees per unit inside the polynomial features


def ray_poly_features(dyaw: float | np.ndarray, dpitch: float | np.ndarray, degree: int = 2) -> np.ndarray:
    y = np.asarray(dyaw, dtype=np.float64) / POLY_SCALE
    p = np.asarray(dpitch, dtype=np.float64) / POLY_SCALE
    cols = [y, p]
    if degree >= 2:
        cols += [y * y, p * p, y * p]
    cols.append(np.ones_like(y))
    return np.stack(cols, axis=-1)


@dataclass
class RayMapping:
    """Maps a wand ray (relative yaw/pitch in degrees) to normalised screen coordinates.

    Uncalibrated it is linear with configured spans; after calibration it is a
    ridge-fitted polynomial (degree chosen by leave-one-out cross-validation).
    """

    h_span_deg: float = 40.0
    v_span_deg: float = 24.0
    coef: np.ndarray | None = None  # (n_features, 2)
    degree: int = 1

    def __call__(self, dyaw: float, dpitch: float) -> tuple[float, float]:
        if self.coef is None:
            return 0.5 - dyaw / self.h_span_deg, 0.5 - dpitch / self.v_span_deg
        uv = ray_poly_features(dyaw, dpitch, self.degree) @ self.coef
        return float(uv[0]), float(uv[1])

    def to_dict(self) -> dict[str, object]:
        return {
            "h_span_deg": self.h_span_deg, "v_span_deg": self.v_span_deg, "degree": self.degree,
            "coef": None if self.coef is None else self.coef.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> "RayMapping":
        coef = d.get("coef")
        return cls(
            float(d.get("h_span_deg", 40.0)), float(d.get("v_span_deg", 24.0)),  # type: ignore[arg-type]
            None if coef is None else np.asarray(coef, dtype=np.float64), int(d.get("degree", 1)),  # type: ignore[arg-type]
        )


@dataclass
class CamMapping:
    """Webcam hand anchor -> screen (for WEBCAM_ONLY mode and drift observation)."""

    gain: float = 2.6
    coef: np.ndarray | None = None  # (4, 2) over [dx, dy, ds, 1]

    def __call__(self, dx: float, dy: float, ds: float) -> tuple[float, float]:
        if self.coef is None:
            return 0.5 + dx * self.gain, 0.5 + dy * self.gain
        uv = np.array([dx, dy, ds, 1.0]) @ self.coef
        return float(uv[0]), float(uv[1])

    def to_dict(self) -> dict[str, object]:
        return {"gain": self.gain, "coef": None if self.coef is None else self.coef.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> "CamMapping":
        coef = d.get("coef")
        return cls(float(d.get("gain", 2.6)), None if coef is None else np.asarray(coef, dtype=np.float64))  # type: ignore[arg-type]


@dataclass
class PointerChannel:
    """A ray source plus its reference ray and re-anchoring offset.

    ``uv = mapping(ray - ref) + offset``. Recentering moves ``ref`` to the current
    ray; re-engaging after a pause solves ``offset`` so the cursor does not jump.
    """

    name: str
    ref: tuple[float, float] | None = None
    offset: tuple[float, float] = (0.0, 0.0)
    _last_rel: tuple[float, float] = field(default=(0.0, 0.0), repr=False)

    def rel(self, yaw: float, pitch: float) -> tuple[float, float]:
        if self.ref is None:
            self.ref = (yaw, pitch)
        self._last_rel = (yaw - self.ref[0], pitch - self.ref[1])
        return self._last_rel

    def uv(self, mapping: RayMapping, yaw: float, pitch: float) -> tuple[float, float]:
        dy, dp = self.rel(yaw, pitch)
        u, v = mapping(dy, dp)
        return u + self.offset[0], v + self.offset[1]

    def recenter(self, mapping: RayMapping, yaw: float, pitch: float, center: tuple[float, float] = (0.5, 0.5)) -> None:
        self.ref = (yaw, pitch)
        u0, v0 = mapping(0.0, 0.0)
        self.offset = (center[0] - u0, center[1] - v0)

    def anchor_yaw(self, mapping: RayMapping, yaw: float, pitch: float, u_target: float) -> None:
        """Re-solve only the yaw reference so the current ray maps to ``u_target`` horizontally.

        iOS restarts its (non-absolute) compass heading on every page load, while pitch is measured
        against gravity and stays valid, so after a reconnect only yaw needs re-aligning."""
        if self.ref is None:
            self.anchor(mapping, yaw, pitch, (u_target, mapping(0.0, 0.0)[1]))
            return
        dp = pitch - self.ref[1]
        dy = yaw - self.ref[0]
        for _ in range(8):  # Newton on a smooth, monotonic (in yaw) calibration polynomial
            f = mapping(dy, dp)[0] + self.offset[0] - u_target
            slope = (mapping(dy + 0.5, dp)[0] - mapping(dy - 0.5, dp)[0]) / 1.0
            if abs(slope) < 1e-6:
                break
            step = f / slope
            dy -= step
            if abs(step) < 1e-4:
                break
        self.ref = (yaw - dy, self.ref[1])

    def anchor(self, mapping: RayMapping, yaw: float, pitch: float, cursor_uv: tuple[float, float]) -> None:
        if self.ref is None:
            self.ref = (yaw, pitch)
        dy, dp = yaw - self.ref[0], pitch - self.ref[1]
        u, v = mapping(dy, dp)
        self.offset = (cursor_uv[0] - u, cursor_uv[1] - v)
