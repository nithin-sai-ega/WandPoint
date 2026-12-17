"""Feature definitions shared by the live engine, the synthetic generator and training.

Keeping these in one module guarantees train/serve parity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------- IMU intent
RATE_SCALE = 50.0  # deg/s per unit
ACC_SCALE = 3.0  # m/s^2 per unit
IMU_FEATURES = (
    "yaw_rate", "pitch_rate", "roll_rate",
    "acc_x", "acc_y", "acc_z",
    "grav_x", "grav_y", "grav_z",
    "sin_landscape", "cos_landscape",
    "left_onset", "right_onset",
    "dt_norm",
)
N_IMU_FEATURES = len(IMU_FEATURES)
STATE_NAMES = ("aiming", "paused_horizontal", "recenter_flick")
N_STATES = len(STATE_NAMES)
NOMINAL_DT = 1.0 / 60.0


def imu_feature_vector(
    yaw_rate: float, pitch_rate: float, roll_rate: float,
    acc: tuple[float, float, float],
    grav_dev: tuple[float, float, float],
    landscape_deg: float,
    left_onset: bool, right_onset: bool,
    dt: float,
) -> np.ndarray:
    lr = math.radians(landscape_deg)
    return np.array([
        yaw_rate / RATE_SCALE, pitch_rate / RATE_SCALE, roll_rate / RATE_SCALE,
        acc[0] / ACC_SCALE, acc[1] / ACC_SCALE, acc[2] / ACC_SCALE,
        grav_dev[0], grav_dev[1], grav_dev[2],
        math.sin(lr), math.cos(lr),
        1.0 if left_onset else 0.0, 1.0 if right_onset else 0.0,
        dt / NOMINAL_DT,
    ], dtype=np.float32)


def gravity_in_device(r: np.ndarray) -> tuple[float, float, float]:
    """World 'up' expressed in the device frame (third row of R), sign-consistent across platforms."""
    return float(r[2, 0]), float(r[2, 1]), float(r[2, 2])


# ------------------------------------------------------------ fusion pointer
ANGLE_SCALE = 30.0  # deg per unit
CAM_SCALE = 4.0
FUSION_FEATURES = (
    "u_imu", "v_imu", "dyaw", "dpitch",
    "cam_dx", "cam_dy", "cam_ds", "c_vis",
    "face_dx", "face_dy", "face_ds", "c_face",
)
N_FUSION_FEATURES = len(FUSION_FEATURES)


@dataclass(slots=True)
class AnchorDelta:
    dx: float = 0.0
    dy: float = 0.0
    ds: float = 0.0
    conf: float = 0.0


def fusion_feature_vector(
    u_imu: float, v_imu: float, dyaw: float, dpitch: float, hand: AnchorDelta, face: AnchorDelta
) -> np.ndarray:
    hc = max(0.0, min(1.0, hand.conf))
    fc = max(0.0, min(1.0, face.conf))
    return np.array([
        u_imu - 0.5, v_imu - 0.5, dyaw / ANGLE_SCALE, dpitch / ANGLE_SCALE,
        hand.dx * CAM_SCALE * hc, hand.dy * CAM_SCALE * hc, hand.ds * CAM_SCALE * hc, hc,
        face.dx * CAM_SCALE * fc, face.dy * CAM_SCALE * fc, face.ds * CAM_SCALE * fc, fc,
    ], dtype=np.float32)
