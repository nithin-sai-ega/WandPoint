"""Wand geometry: W3C device orientation -> pointing ray, ray rates, tilt features.

Device frame (W3C): x to the right of the screen, y toward the top edge, z out of
the screen. ``deviceorientation`` (alpha, beta, gamma) is the intrinsic Z-X'-Y''
rotation taking the device frame to the earth frame, so R = Rz(a) Rx(b) Ry(g).

In the vertical wand grip the top edge points at the monitor, so the pointing
ray is the device +y axis: p = R e_y = (-sin a cos b, cos a cos b, sin b).
Gamma is roll about the ray itself and does not move the cursor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DEG = math.pi / 180.0


def rotation_matrix(alpha_deg: float, beta_deg: float, gamma_deg: float) -> np.ndarray:
    a, b, g = alpha_deg * DEG, beta_deg * DEG, gamma_deg * DEG
    ca, sa, cb, sb, cg, sg = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(g), math.sin(g)
    rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cb, -sb], [0.0, sb, cb]])
    ry = np.array([[cg, 0.0, sg], [0.0, 1.0, 0.0], [-sg, 0.0, cg]])
    return rz @ rx @ ry


def ray_from_orientation(alpha_deg: float, beta_deg: float) -> tuple[float, float]:
    """Return (yaw_deg, pitch_deg) of the wand ray. Yaw grows counter-clockwise seen from above."""
    a, b = alpha_deg * DEG, beta_deg * DEG
    px, py, pz = -math.sin(a) * math.cos(b), math.cos(a) * math.cos(b), math.sin(b)
    yaw = math.degrees(math.atan2(py, px)) - 90.0
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, pz))))
    return wrap_deg(yaw), pitch


# DeviceMotion.rotationRate axis conventions. The W3C spec says alpha/beta/gamma are rates about
# device z/x/y. WebKit (every browser on iPhone/iPad) reports them about x/y/z instead; measured on an
# iPhone 17 Pro Max, iOS 18: correlation with orientation-derived body rates 0.97 under "webkit"
# and about 0 under "w3c".
GYRO_CONVENTIONS = ("w3c", "webkit")


def canonical_rot(rot: tuple[float, float, float], convention: str) -> tuple[float, float, float]:
    """Reorder a rotationRate sample into the W3C (alpha=z, beta=x, gamma=y) order ray_rates expects."""
    if convention == "webkit":
        return (rot[2], rot[0], rot[1])
    return rot


def gyro_prior_from_user_agent(ua: str) -> str:
    return "webkit" if any(k in ua for k in ("iPhone", "iPad", "iPod")) else "w3c"


class GyroAxisCheck:
    """Decides the rotationRate convention from the data: whichever one makes the gyro agree with
    the orientation stream wins. Starts from a user-agent prior and settles within a few seconds of
    real movement, so an unexpected browser or OS change can't silently scramble the axes again."""

    def __init__(self, prior: str = "w3c", min_samples: int = 90, min_rate_dps: float = 5.0) -> None:
        self.convention = prior
        self.min_samples = min_samples
        self.min_rate_dps = min_rate_dps
        self.decided = False
        self.n = 0
        self.scores: dict[str, float] = {c: 0.0 for c in GYRO_CONVENTIONS}
        self._s = {c: np.zeros((2, 3)) for c in GYRO_CONVENTIONS}  # per axis: sum gx*ox, gx^2, ox^2

    def reset(self, prior: str) -> None:
        self.__init__(prior, self.min_samples, self.min_rate_dps)  # type: ignore[misc]

    def update(self, r: np.ndarray, rot: tuple[float, float, float], ori_rates: tuple[float, float]) -> bool:
        """Feed one sample; returns True when the convention was just decided."""
        if self.decided or max(abs(ori_rates[0]), abs(ori_rates[1])) < self.min_rate_dps:
            return False
        if max(abs(ori_rates[0]), abs(ori_rates[1])) > 400.0:
            return False  # orientation wrap or a dropped packet
        for c in GYRO_CONVENTIONS:
            g = ray_rates(r, canonical_rot(rot, c))
            s = self._s[c]
            for k in range(2):
                s[k] += (g[k] * ori_rates[k], g[k] * g[k], ori_rates[k] * ori_rates[k])
        self.n += 1
        if self.n < self.min_samples:
            return False
        for c in GYRO_CONVENTIONS:
            s = self._s[c]
            self.scores[c] = float(np.mean(s[:, 0] / np.sqrt(np.maximum(s[:, 1] * s[:, 2], 1e-9))))
        best = max(self.scores, key=self.scores.__getitem__)
        if self.scores[best] < 0.5:
            self.reset(self.convention)  # not enough clean motion yet; keep the prior and retry
            return False
        self.convention = best
        self.decided = True
        return True


def wrap_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def ray_rates(r: np.ndarray, rot_dps: tuple[float, float, float]) -> tuple[float, float, float]:
    """Convert a gyro sample to wand ray rates.

    ``rot_dps`` is DeviceMotion rotationRate (alpha, beta, gamma) in deg/s, i.e.
    angular velocity about device (z, x, y). Returns (yaw_rate, pitch_rate,
    roll_rate) in deg/s using the exact kinematics dp/dt = w x p.
    """
    w_dev = np.array([rot_dps[1], rot_dps[2], rot_dps[0]], dtype=np.float64)  # (x, y, z)
    w = r @ w_dev
    p = r[:, 1]
    dp = np.cross(w, p)
    horiz2 = p[0] * p[0] + p[1] * p[1]
    if horiz2 < 1e-6:
        return 0.0, 0.0, float(w @ p)
    yaw_rate = (p[0] * dp[1] - p[1] * dp[0]) / horiz2
    pitch_rate = dp[2] / math.sqrt(horiz2)
    roll_rate = float(w @ p)
    return float(yaw_rate), float(pitch_rate), roll_rate


@dataclass(slots=True)
class TiltFeatures:
    landscape_deg: float  # elevation of device x axis above horizontal (0 = portrait, 90 = landscape)
    flat_tilt_deg: float  # angle between screen normal and vertical (0 = lying flat)
    gravity_unit: tuple[float, float, float]


def tilt_features(
    ori: tuple[float, float, float] | None, acc_g: tuple[float, float, float]
) -> TiltFeatures:
    """Sign-agnostic tilt measures (iOS and Android disagree on gravity sign)."""
    gx, gy, gz = acc_g
    gn = math.sqrt(gx * gx + gy * gy + gz * gz)
    if gn > 1e-3:
        gu = (gx / gn, gy / gn, gz / gn)
    else:
        gu = (0.0, 0.0, 1.0)
    if ori is not None:
        b, g = ori[1] * DEG, ori[2] * DEG
        x_up = abs(math.cos(b) * math.sin(g))  # world-z component of device x axis
        z_up = abs(math.cos(b) * math.cos(g))  # world-z component of device z axis
    else:
        x_up, z_up = abs(gu[0]), abs(gu[2])
    landscape = math.degrees(math.asin(min(1.0, x_up)))
    flat_tilt = math.degrees(math.acos(min(1.0, z_up)))
    return TiltFeatures(landscape, flat_tilt, gu)


def unwrap_delta(prev_deg: float, cur_deg: float) -> float:
    return wrap_deg(cur_deg - prev_deg)
