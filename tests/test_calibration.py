"""Milestone 5: 9-point calibration fit, persistence and the live calibration flow."""

from __future__ import annotations

import time

import numpy as np
import pytest

from wandpoint.config import AppConfig
from wandpoint.ml import calibrate as cal
from wandpoint.ml.calibrate import CalibrationProfile, CalibrationSample, TARGETS_UV, fit_calibration
from wandpoint.protocol import Button, ButtonAction
from wandpoint.sim import WandPose

from conftest import make_rig, needs_checkpoints

H_SPAN, V_SPAN, YAW0, PITCH0 = 36.0, 21.0, 40.0, 14.0


def pose_for(u: float, v: float) -> WandPose:
    """Ground-truth geometry used by the tests: linear spans around a center ray."""
    return WandPose(yaw=YAW0 - (u - 0.5) * H_SPAN, pitch=PITCH0 - (v - 0.5) * V_SPAN)


def glide(rig, start: WandPose, end: WandPose, seconds: float = 0.35, settle: float = 0.4) -> None:
    """Minimum-jerk move between poses (a real hand never teleports), then hold still."""
    n = int(seconds * rig.sim.rate)
    for i in range(1, n + 1):
        s = i / n
        s = 10 * s**3 - 15 * s**4 + 6 * s**5
        rig.imu(WandPose(start.yaw + (end.yaw - start.yaw) * s, start.pitch + (end.pitch - start.pitch) * s))
    rig.hold(end, settle)


def make_samples(noise: float = 0.0, seed: int = 0) -> list[CalibrationSample]:
    rng = np.random.default_rng(seed)
    out = []
    for u, v in TARGETS_UV:
        p = pose_for(u, v)
        out.append(CalibrationSample(u, v, p.yaw + rng.normal(0, noise), p.pitch + rng.normal(0, noise),
                                     (0.4 + 0.1 * (u - 0.5), 0.6, 0.12, 0.9), (0.5, 0.3, 0.15, 0.9), 15, noise))
    return out


def test_fit_recovers_linear_mapping():
    prof = fit_calibration(make_samples(0.05), "TEST", 600, 340)
    assert prof.report["ray_loo_err_uv"] < 0.01
    for u, v in ((0.3, 0.7), (0.8, 0.2)):
        p = pose_for(u, v)
        got = prof.ray_mapping(p.yaw - prof.ref_ray[0], p.pitch - prof.ref_ray[1])
        assert got == pytest.approx((u, v), abs=0.01)
    assert prof.report["h_span_deg"] == pytest.approx(H_SPAN, rel=0.05)
    assert prof.hand_ref is not None and prof.cam_mapping.coef is not None


def test_profile_roundtrip(tmp_path):
    prof = fit_calibration(make_samples(), "TEST", 600, 340)
    path = prof.save(tmp_path / "c.json")
    back = CalibrationProfile.load(path)
    assert back is not None
    assert np.allclose(back.ray_mapping.coef, prof.ray_mapping.coef)
    assert back.ref_ray == pytest.approx(prof.ref_ray)


def test_too_few_points_rejected():
    with pytest.raises(ValueError):
        fit_calibration(make_samples()[:3], "TEST", 600, 340)


@needs_checkpoints
def test_fusion_adaptation_is_fast(ckpt_dir):
    from wandpoint.ml.inference import load_fusion

    t0 = time.perf_counter()
    model, metrics = cal.adapt_fusion(load_fusion(ckpt_dir / "fusion_pointer.pt"), 597, 336, 650)
    assert time.perf_counter() - t0 < 6.0  # spec: ~1-2 s on a laptop CPU (CI headroom)
    assert metrics["uv_err_fused_vis"] < metrics["uv_err_imu_vis"]


def test_live_calibration_flow(tmp_path, monkeypatch):
    monkeypatch.setattr(cal, "PROFILE_PATH", tmp_path / "calibration.json")
    monkeypatch.setattr(CalibrationProfile, "save", lambda self, path=tmp_path / "calibration.json": path)
    dispatched = []
    cfg = AppConfig()
    cfg.pointer.style = "absolute"  # this test checks that aiming lands on known targets
    rig = make_rig(cfg)
    rig.engine.set_dispatcher(lambda fn, *a: dispatched.append((fn, a)))
    rig.hold(pose_for(0.5, 0.5), 0.3)
    assert rig.engine.start_calibration()["ok"]
    moves = len(rig.backend.of_kind("move"))
    prev = pose_for(0.5, 0.5)
    for u, v in TARGETS_UV:
        glide(rig, prev, pose_for(u, v))
        prev = pose_for(u, v)
        rig.send(rig.sim.button(Button.LEFT, ButtonAction.DOWN))
        rig.send(rig.sim.button(Button.LEFT, ButtonAction.UP))
    assert not rig.backend.of_kind("button"), "calibration taps must not click"
    assert len(rig.backend.of_kind("move")) == moves, "cursor held during calibration"
    deadline = time.perf_counter() + 10
    while not dispatched and time.perf_counter() < deadline:
        time.sleep(0.02)
    assert dispatched, "background fit never finished"
    fn, args = dispatched[0]
    fn(*args)  # runs _calibration_done on the 'engine thread'
    assert rig.engine.calibration is None and rig.engine.profile is not None
    # Now aiming at a known target lands on it (absolute after calibration).
    glide(rig, prev, pose_for(0.25, 0.75), settle=0.6)
    x, y = rig.backend.of_kind("move")[-1].args
    assert x == pytest.approx(0.25 * 3839, abs=40) and y == pytest.approx(0.75 * 2159, abs=40)


def test_moving_hand_tap_is_rejected():
    rig = make_rig(AppConfig())
    rig.hold(pose_for(0.5, 0.5), 0.3)
    assert rig.engine.start_calibration()["ok"]
    for i in range(18):  # still sweeping toward the target while tapping
        rig.imu(WandPose(YAW0 - i * 0.6, PITCH0))
    rig.send(rig.sim.button(Button.LEFT, ButtonAction.DOWN))
    sess = rig.engine.calibration
    assert sess is not None and sess.index == 0 and "moving" in (sess.status()["hint"] or "")
    rig.hold(WandPose(YAW0 - 10.8, PITCH0), 0.5)
    rig.send(rig.sim.button(Button.LEFT, ButtonAction.DOWN))
    assert sess.index == 1 and sess.status()["hint"] is None
