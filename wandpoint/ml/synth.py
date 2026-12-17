"""Synthetic training data so the baseline checkpoints work out of the box.

IMU sequences simulate: intentional minimum-jerk aiming moves and fixations,
physiological hand tremor (6-12 Hz, amplitude-modulated), gyro bias random walk,
white noise, irregular Safari sample timing with dropped frames, thumb-tap
click recoil impulses (damped oscillations plus an accelerometer spike),
landscape "pause" rotations (and near-miss tilts that must NOT pause), and
recenter wrist flicks.

Fusion samples simulate the physical scene: screen + top-center webcam, a hand
holding the wand that shifts with the body (chair shifts/leaning) and reaches
slightly toward targets, a head, IMU yaw drift, calibration imperfection and
webcam noise/dropouts. Targets are computed by exact ray-plane intersection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from wandpoint.ml.features import ACC_SCALE, CAM_SCALE, RATE_SCALE, ANGLE_SCALE, NOMINAL_DT

FINE_HZ = 1000.0


# =========================================================== IMU sequences
@dataclass
class ImuSequence:
    features: np.ndarray  # (N, F) float32
    omega: np.ndarray  # (N, 2) float32 target yaw/pitch rate (scaled)
    gate: np.ndarray  # (N,) float32 recoil gate target
    state: np.ndarray  # (N,) int64 state label
    raw_omega: np.ndarray  # (N, 2) float32 measured (scaled) for baseline metrics


def _min_jerk(n: int) -> tuple[np.ndarray, np.ndarray]:
    tau = np.linspace(0.0, 1.0, n, endpoint=False)
    pos = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    vel = 30 * tau**2 - 60 * tau**3 + 30 * tau**4
    return pos, vel


def _intended_motion(rng: np.random.Generator, n_fine: int) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Intended yaw/pitch (deg) on the fine grid + list of dwell intervals (fine indices)."""
    yaw = np.zeros(n_fine)
    pitch = np.zeros(n_fine)
    dwells: list[tuple[int, int]] = []
    i = 0
    cur = np.array([rng.uniform(-10, 10), rng.uniform(-6, 6)])
    while i < n_fine:
        # dwell / fixation
        d = int(rng.uniform(0.15, 1.2) * FINE_HZ)
        end = min(i + d, n_fine)
        yaw[i:end], pitch[i:end] = cur
        dwells.append((i, end))
        i = end
        if i >= n_fine:
            break
        if rng.random() < 0.2:
            # smooth pursuit (e.g. following a line of text)
            m = int(rng.uniform(0.4, 1.5) * FINE_HZ)
            end = min(i + m, n_fine)
            t = np.arange(end - i) / FINE_HZ
            vy, vp = rng.normal(0, 8), rng.normal(0, 4)
            yaw[i:end] = cur[0] + vy * t
            pitch[i:end] = cur[1] + vp * t
            cur = np.array([yaw[end - 1], pitch[end - 1]])
            i = end
            continue
        # minimum-jerk saccade-like move
        target = np.array([rng.uniform(-22, 22), rng.uniform(-13, 13)])
        amp = float(np.linalg.norm(target - cur))
        dur = float(np.clip(0.12 + 0.012 * amp + rng.normal(0, 0.05), 0.12, 0.8))
        m = max(int(dur * FINE_HZ), 2)
        end = min(i + m, n_fine)
        pos, _ = _min_jerk(m)
        yaw[i:end] = cur[0] + (target[0] - cur[0]) * pos[: end - i]
        pitch[i:end] = cur[1] + (target[1] - cur[1]) * pos[: end - i]
        cur = target
        i = end
    return yaw, pitch, dwells


def _tremor(rng: np.random.Generator, t: np.ndarray, scale: float) -> np.ndarray:
    out = np.zeros_like(t)
    for _ in range(rng.integers(2, 4)):
        f = rng.uniform(6.0, 12.0)
        a = rng.uniform(0.15, 1.2) * scale
        am = 1.0 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.1, 0.6) * t + rng.uniform(0, 6.28))
        out += a * am * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))
    return out


def synth_imu_sequence(rng: np.random.Generator, duration_s: float = 30.0) -> ImuSequence:
    n_fine = int(duration_s * FINE_HZ)
    t_fine = np.arange(n_fine) / FINE_HZ
    yaw_i, pitch_i, dwells = _intended_motion(rng, n_fine)

    # Light smoothing of intent (human motion is band-limited) and derivative.
    k = np.hanning(15)
    k /= k.sum()
    yaw_i = np.convolve(yaw_i, k, mode="same")
    pitch_i = np.convolve(pitch_i, k, mode="same")
    yaw_rate_i = np.gradient(yaw_i, 1.0 / FINE_HZ)
    pitch_rate_i = np.gradient(pitch_i, 1.0 / FINE_HZ)
    edge = 8
    yaw_rate_i[:edge] = yaw_rate_i[-edge:] = 0.0
    pitch_rate_i[:edge] = pitch_rate_i[-edge:] = 0.0

    state = np.zeros(n_fine, dtype=np.int64)
    gate = np.zeros(n_fine, dtype=np.float32)
    meas_yaw = yaw_rate_i.copy()
    meas_pitch = pitch_rate_i.copy()
    meas_roll = np.zeros(n_fine)
    acc = rng.normal(0.0, 0.03, size=(n_fine, 3))
    left_onset_t: list[float] = []
    right_onset_t: list[float] = []

    # Roll angle (landscape pauses + near misses) and base pitch of the grip.
    roll = np.full(n_fine, rng.normal(0.0, 4.0))
    base_pitch = rng.uniform(-5.0, 35.0)
    for _ in range(rng.poisson(0.8)):
        start = int(rng.uniform(0.05, 0.85) * n_fine)
        ramp = int(rng.uniform(0.2, 0.45) * FINE_HZ)
        hold = int(rng.uniform(0.6, 3.0) * FINE_HZ)
        near_miss = rng.random() < 0.4
        peak = rng.uniform(15.0, 42.0) if near_miss else rng.uniform(62.0, 90.0)
        peak *= rng.choice([-1.0, 1.0])
        seg = np.concatenate([np.linspace(0, 1, ramp), np.ones(hold), np.linspace(1, 0, ramp)])
        end = min(start + len(seg), n_fine)
        roll[start:end] += peak * seg[: end - start]

    # Taps during fixations -> recoil impulses.
    for a, b in dwells:
        if b - a < 0.25 * FINE_HZ or rng.random() > 0.55:
            continue
        t_tap = a / FINE_HZ + rng.uniform(0.08, (b - a) / FINE_HZ - 0.08)
        (left_onset_t if rng.random() < 0.8 else right_onset_t).append(t_tap)
        lag = rng.uniform(-0.01, 0.03)
        t0 = t_tap + lag
        tau = rng.uniform(0.012, 0.035)
        f = rng.uniform(12.0, 28.0)
        amp_p = rng.uniform(15.0, 90.0) * (-1.0 if rng.random() < 0.8 else 1.0)
        amp_y = rng.uniform(0.1, 0.45) * amp_p * rng.choice([-1.0, 1.0])
        mask = t_fine >= t0
        dtp = t_fine[mask] - t0
        env = np.exp(-dtp / tau) * np.sin(2 * np.pi * f * dtp)
        meas_pitch[mask] += amp_p * env
        meas_yaw[mask] += amp_y * env
        meas_roll[mask] += 0.3 * amp_y * env
        acc[mask, 2] += rng.uniform(0.5, 3.0) * np.exp(-dtp / (0.6 * tau)) * np.sin(2 * np.pi * 1.7 * f * dtp)
        g_end = t_tap + float(np.clip(max(lag, 0.0) + 4 * tau, 0.06, 0.09))
        gate[(t_fine >= t_tap) & (t_fine < g_end)] = 1.0

    # Recenter flicks (fast out-and-back yaw pulse) during fixations.
    for _ in range(rng.poisson(0.5)):
        a, b = dwells[rng.integers(len(dwells))]
        if b - a < 0.3 * FINE_HZ:
            continue
        s = a + int(0.05 * FINE_HZ)
        half = int(rng.uniform(0.05, 0.075) * FINE_HZ)
        amp = rng.uniform(250.0, 500.0) * rng.choice([-1.0, 1.0])
        pulse = np.concatenate([np.sin(np.linspace(0, np.pi, half)), -np.sin(np.linspace(0, np.pi, half))]) * amp
        e = min(s + len(pulse), n_fine)
        meas_yaw[s:e] += pulse[: e - s]
        meas_pitch[s:e] += 0.15 * pulse[: e - s] * rng.normal()
        state[s : min(e + int(0.03 * FINE_HZ), n_fine)] = 2

    # Roll rate from the roll trace; label landscape pause from geometry.
    meas_roll += np.gradient(roll, 1.0 / FINE_HZ)
    pitch_abs = base_pitch + pitch_i
    landscape = np.degrees(np.arcsin(np.clip(np.abs(np.cos(np.radians(pitch_abs)) * np.sin(np.radians(roll))), 0, 1)))
    state[(landscape > 50.0) & (state == 0)] = 1

    # Tremor, bias random walk, white noise.
    trem_scale = rng.uniform(0.4, 1.8)
    meas_yaw += _tremor(rng, t_fine, trem_scale)
    meas_pitch += _tremor(rng, t_fine, trem_scale)
    meas_roll += _tremor(rng, t_fine, trem_scale * 0.6)
    for arr in (meas_yaw, meas_pitch, meas_roll):
        bias = rng.uniform(-1.0, 1.0) + np.cumsum(rng.normal(0.0, 0.05 / math.sqrt(FINE_HZ), n_fine))
        arr += bias + rng.normal(0.0, rng.uniform(0.1, 0.4), n_fine)

    # Motion-induced acceleration (lever arm ~8 cm) on top of noise/recoil.
    lever = 0.08
    acc[:, 0] += lever * np.radians(np.gradient(yaw_rate_i, 1.0 / FINE_HZ)) * 0.05
    acc[:, 1] += lever * np.radians(np.gradient(pitch_rate_i, 1.0 / FINE_HZ)) * 0.05

    # Irregular Safari sample times (55-100 Hz, jitter, dropped frames).
    rate = rng.uniform(55.0, 100.0)
    times = [0.02]
    while True:
        dt = (1.0 / rate) * (1.0 + rng.normal(0, 0.08))
        if rng.random() < 0.02:
            dt *= 2.0
        nxt = times[-1] + max(dt, 0.004)
        if nxt >= duration_s - 0.02:
            break
        times.append(nxt)
    ts = np.asarray(times)
    idx = np.clip((ts * FINE_HZ).astype(int), 0, n_fine - 1)
    dts = np.diff(ts, prepend=ts[0] - 1.0 / rate)

    # Gravity in device frame from (yaw, pitch, roll) at each sample.
    b = np.radians(pitch_abs[idx])
    g = np.radians(roll[idx])
    grav = np.stack([-np.cos(b) * np.sin(g), np.sin(b), np.cos(b) * np.cos(g)], axis=1)
    land = np.radians(landscape[idx])

    left = np.zeros(len(ts), dtype=np.float32)
    right = np.zeros(len(ts), dtype=np.float32)
    for arr, onsets in ((left, left_onset_t), (right, right_onset_t)):
        for to in onsets:
            j = int(np.searchsorted(ts, to))
            if j < len(ts):
                arr[j] = 1.0

    feats = np.stack([
        meas_yaw[idx] / RATE_SCALE, meas_pitch[idx] / RATE_SCALE, meas_roll[idx] / RATE_SCALE,
        acc[idx, 0] / ACC_SCALE, acc[idx, 1] / ACC_SCALE, acc[idx, 2] / ACC_SCALE,
        grav[:, 0], grav[:, 1], grav[:, 2],
        np.sin(land), np.cos(land),
        left, right,
        dts / NOMINAL_DT,
    ], axis=1).astype(np.float32)

    # Target: intended rate; zero during flicks and paused-horizontal (no cursor motion intended).
    omega_t = np.stack([yaw_rate_i[idx], pitch_rate_i[idx]], axis=1) / RATE_SCALE
    st = state[idx]
    omega_t[st != 0] = 0.0
    raw = np.stack([meas_yaw[idx], meas_pitch[idx]], axis=1) / RATE_SCALE
    return ImuSequence(feats, omega_t.astype(np.float32), gate[idx], st, raw.astype(np.float32))


def window_dataset(seqs: list[ImuSequence], window: int, rng: np.random.Generator, n: int):
    """Sample n windows ending at random indices: X (n, T, F), omega (n, 2), gate (n,), state (n,), raw (n, 2)."""
    lens = np.array([len(s.features) for s in seqs])
    which = rng.choice(len(seqs), size=n, p=lens / lens.sum())
    X = np.empty((n, window, seqs[0].features.shape[1]), dtype=np.float32)
    om = np.empty((n, 2), dtype=np.float32)
    gt = np.empty(n, dtype=np.float32)
    stt = np.empty(n, dtype=np.int64)
    raw = np.empty((n, 2), dtype=np.float32)
    # Oversample recoil and flick frames (rare events).
    for k, si in enumerate(which):
        s = seqs[si]
        if rng.random() < 0.25:
            special = np.flatnonzero((s.gate > 0) | (s.state == 2))
            end = int(rng.choice(special)) if len(special) else int(rng.integers(window, len(s.features)))
        else:
            end = int(rng.integers(window, len(s.features)))
        end = max(end, window - 1)
        start = end - window + 1
        if start < 0:
            pad = -start
            block = np.concatenate([np.repeat(s.features[:1], pad, axis=0), s.features[: end + 1]])
        else:
            block = s.features[start : end + 1]
        X[k] = block
        om[k], gt[k], stt[k], raw[k] = s.omega[end], s.gate[end], s.state[end], s.raw_omega[end]
    return X, om, gt, stt, raw


# ========================================================= fusion samples
@dataclass
class SceneParams:
    screen_w_mm: tuple[float, float] = (500.0, 720.0)
    aspect: float = 16.0 / 9.0
    bezel_mm: float = 20.0
    hand_z_mm: tuple[float, float] = (420.0, 900.0)
    focal_norm: float = 0.6  # f / image width (~80 deg HFOV)
    image_aspect: float = 16.0 / 9.0
    hand_size_k: float = 90.0  # apparent hand size = k / z (normalised width units)
    face_size_k: float = 110.0
    reach_rho: tuple[float, float] = (0.0, 0.25)
    drift_yaw_deg: float = 4.0
    drift_pitch_deg: float = 1.0
    vision_dropout: float = 0.3


@dataclass
class FusionBatch:
    x: np.ndarray  # (n, 12)
    parallax: np.ndarray  # (n, 2)
    drift: np.ndarray  # (n, 2)
    total: np.ndarray  # (n, 2) = target uv - u_imu
    u_imu: np.ndarray  # (n, 2)
    target: np.ndarray  # (n, 2)


def _hit_uv(p: np.ndarray, yaw_r: np.ndarray, pitch: np.ndarray, w: np.ndarray, h: np.ndarray, bezel: float) -> np.ndarray:
    """Intersect a ray from p (n,3) with direction (yaw right-positive, pitch up-positive) with plane z=0."""
    yr, pr = np.radians(yaw_r), np.radians(pitch)
    d = np.stack([np.cos(pr) * np.sin(yr), np.sin(pr), -np.cos(pr) * np.cos(yr)], axis=1)
    t = -p[:, 2] / np.minimum(d[:, 2], -1e-3)
    hit = p + d * t[:, None]
    u = (hit[:, 0] + w / 2) / w
    v = (-bezel - hit[:, 1]) / h
    return np.stack([u, v], axis=1)


def _ray_to(p: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = target - p
    yaw_r = np.degrees(np.arctan2(d[:, 0], -d[:, 2]))
    pitch = np.degrees(np.arctan2(d[:, 1], np.hypot(d[:, 0], d[:, 2])))
    return yaw_r, pitch


def _project(p: np.ndarray, f: float, img_aspect: float, size_k: float) -> np.ndarray:
    x = 0.5 + f * p[:, 0] / p[:, 2]
    y = 0.5 - f * img_aspect * p[:, 1] / p[:, 2] + 0.1
    s = size_k / p[:, 2]
    return np.stack([x, y, s], axis=1)


def synth_fusion_batch(rng: np.random.Generator, n: int, scene: SceneParams | None = None) -> FusionBatch:
    sc = scene or SceneParams()
    w = rng.uniform(*sc.screen_w_mm, n)
    h = w / sc.aspect
    bez = sc.bezel_mm
    center = np.stack([np.zeros(n), -bez - h / 2, np.zeros(n)], axis=1)

    # Calibration-time hand/face position.
    p0 = np.stack([rng.uniform(40, 260, n), -bez - h + rng.uniform(-200, 120, n), rng.uniform(*sc.hand_z_mm, n)], axis=1)
    face0 = np.stack([rng.uniform(-80, 80, n), rng.uniform(-90, 60, n), p0[:, 2] + rng.uniform(60, 220, n)], axis=1)

    # Body shift (chair, leaning) moves hand and face together; reach moves the hand toward the target.
    body = rng.normal(0.0, 1.0, (n, 3)) * np.array([60.0, 30.0, 70.0])
    body *= (rng.random(n) < 0.85)[:, None]
    target_px = np.stack([rng.uniform(-0.5, 0.5, n) * w, -bez - rng.uniform(0, 1, n) * h, np.zeros(n)], axis=1)
    rho = rng.uniform(*sc.reach_rho, n)
    reach = (target_px - center) * rho[:, None] * np.array([1.0, 1.0, 0.0])
    p = p0 + body + reach + rng.normal(0, 12.0, (n, 3))
    face = face0 + body + rng.normal(0, 6.0, (n, 3))

    yaw_true, pitch_true = _ray_to(p, target_px)
    yaw_c, pitch_c = _ray_to(p0, center)
    drift_y = rng.normal(0, sc.drift_yaw_deg, n) * (rng.random(n) < 0.8)
    drift_p = rng.normal(0, sc.drift_pitch_deg, n)
    gain = 1.0 + rng.normal(0, 0.03, (n, 2))  # calibration imperfection

    yaw_meas = yaw_true + drift_y
    pitch_meas = pitch_true + drift_p
    # Engine convention: dyaw grows counter-clockwise (turning right is negative).
    dyaw = -(yaw_meas - yaw_c)
    dpitch = pitch_meas - pitch_c

    u_imu = _hit_uv(p0, yaw_c + (yaw_meas - yaw_c) * gain[:, 0], pitch_c + (pitch_meas - pitch_c) * gain[:, 1], w, h, bez)
    u_nodrift = _hit_uv(p0, yaw_true, pitch_true, w, h, bez)
    target = np.stack([(target_px[:, 0] + w / 2) / w, (-bez - target_px[:, 1]) / h], axis=1)
    parallax = target - u_nodrift
    drift = u_nodrift - u_imu

    cam = _project(p, sc.focal_norm, sc.image_aspect, sc.hand_size_k)
    cam0 = _project(p0, sc.focal_norm, sc.image_aspect, sc.hand_size_k)
    fc = _project(face, sc.focal_norm, sc.image_aspect, sc.face_size_k)
    fc0 = _project(face0, sc.focal_norm, sc.image_aspect, sc.face_size_k)

    c_vis = np.where(rng.random(n) < sc.vision_dropout, rng.uniform(0.0, 0.3, n), rng.uniform(0.55, 1.0, n))
    c_face = np.where(rng.random(n) < 0.2, 0.0, rng.uniform(0.5, 1.0, n))
    cam_d = cam - cam0 + rng.normal(0, 0.006, (n, 3)) + rng.normal(0, 0.08, (n, 3)) * (1 - c_vis)[:, None] ** 2
    face_d = fc - fc0 + rng.normal(0, 0.004, (n, 3))

    hc = c_vis[:, None]
    fcn = c_face[:, None]
    x = np.concatenate([
        u_imu - 0.5,
        (dyaw / ANGLE_SCALE)[:, None], (dpitch / ANGLE_SCALE)[:, None],
        cam_d * CAM_SCALE * hc, hc,
        face_d * CAM_SCALE * fcn, fcn,
    ], axis=1).astype(np.float32)
    return FusionBatch(
        x=x, parallax=parallax.astype(np.float32), drift=drift.astype(np.float32),
        total=(target - u_imu).astype(np.float32), u_imu=u_imu.astype(np.float32), target=target.astype(np.float32),
    )


def scene_from_monitor(width_mm: float, height_mm: float, hand_z_mm: float | None = None) -> SceneParams:
    """Scene prior adapted to the user's measured monitor (used by calibration fine-tuning)."""
    sc = SceneParams()
    if width_mm > 100 and height_mm > 50:
        sc.screen_w_mm = (width_mm * 0.97, width_mm * 1.03)
        sc.aspect = width_mm / height_mm
    if hand_z_mm is not None:
        sc.hand_z_mm = (max(250.0, hand_z_mm * 0.75), hand_z_mm * 1.25)
    return sc
