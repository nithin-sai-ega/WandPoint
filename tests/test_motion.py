"""Relative (air-mouse) and point-style pointing: stillness under real hand tremor, precision vs
reach, edge slip, staying in step with the phone, iPhone gyro axis order, webcam trust gating, and
everyday recording."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from wandpoint import engine as engine_mod
from wandpoint.config import AppConfig, PointerMode
from wandpoint.desktop.win32_input import MouseButton
from wandpoint.geometry import GyroAxisCheck
from wandpoint.ml.calibrate import CalibrationProfile
from wandpoint.motion import MotionSettings, RelativePointer
from wandpoint.pointer import CamMapping, RayMapping
from wandpoint.protocol import Button, ButtonAction
from wandpoint.sim import WandPose
from wandpoint.vision.types import Anchor

from conftest import FakeVision, SimClock, make_rig

W, H = 3839, 2159


def rel_rig(**kw):
    cfg = AppConfig()
    cfg.pointer.style = "relative"
    return make_rig(cfg, **kw)


def tremor_pose(t: float, yaw0: float = 0.0, pitch0: float = 15.0, rng=None) -> WandPose:
    """A hand 'holding still': 9 Hz physiological tremor + slow postural sway + sensor noise."""
    n = rng.normal(0, 0.02, 2) if rng is not None else (0.0, 0.0)
    yaw = yaw0 + 0.12 * math.sin(2 * math.pi * 9.0 * t) + 0.25 * math.sin(2 * math.pi * 0.45 * t + 1.0) + n[0]
    pitch = pitch0 + 0.10 * math.sin(2 * math.pi * 8.3 * t + 0.4) + 0.2 * math.sin(2 * math.pi * 0.6 * t) + n[1]
    return WandPose(yaw, pitch)


def cursor_range_px(rig, seconds: float, start_t: float = 0.0) -> float:
    rng = np.random.default_rng(1)
    pts = []
    for i in range(int(seconds * 60)):
        rig.imu(tremor_pose(start_t + i / 60, rng=rng))
        pts.append(rig.backend.cursor_pos())
    a = np.asarray(pts)
    return float(np.hypot(np.ptp(a[:, 0]), np.ptp(a[:, 1])))


def test_relative_hand_tremor_keeps_cursor_still():
    rig = rel_rig()
    rig.hold(WandPose(0, 15), 0.5)
    assert cursor_range_px(rig, 4.0) < 3.0


def test_absolute_style_shows_the_tremor_relative_style_removes():
    cfg = AppConfig()
    cfg.pointer.style = "absolute"
    rig = make_rig(cfg)
    rig.hold(WandPose(0, 15), 0.5)
    assert cursor_range_px(rig, 4.0) > 30.0  # what you saw: sway x ~100 px/deg on a 4K screen


def test_slow_moves_are_precise_fast_moves_reach():
    def travel(seconds: float, degrees: float) -> float:
        rig = rel_rig()
        rig.hold(WandPose(0, 15), 0.3)
        x0 = rig.backend.cursor_pos()[0]
        n = int(seconds * 60)
        for i in range(1, n + 1):
            s = i / n
            s = 10 * s**3 - 15 * s**4 + 6 * s**5
            rig.imu(WandPose(-degrees * s, 15))
        rig.hold(WandPose(-degrees, 15), 0.3)
        return rig.backend.cursor_pos()[0] - x0

    slow = travel(3.0, 6.0)  # ~3 deg/s average: a careful approach to a small target
    fast = travel(0.25, 6.0)  # ~36 deg/s average: a flick
    assert 0 < slow < fast
    assert slow < 0.35 * 6.0 / 40.0 * W * 1.3  # precision gain: well under 1:1
    flick = travel(0.3, 25.0)
    assert flick > 0.45 * W  # a quick 25 deg turn crosses most of the screen


def test_edge_slip_has_no_dead_travel():
    rig = rel_rig()
    rig.hold(WandPose(0, 15), 0.3)
    for i in range(1, 31):
        rig.imu(WandPose(-3.0 * i, 15))  # big fast turn right: cursor pins at the right edge
    rig.hold(WandPose(-90, 15), 0.3)
    assert rig.backend.cursor_pos()[0] == pytest.approx(W, abs=1)
    for i in range(1, 11):
        rig.imu(WandPose(-90 + 1.5 * i, 15))  # turning back left moves it immediately
    rig.hold(WandPose(-75, 15), 0.3)
    assert rig.backend.cursor_pos()[0] < W - 200


def test_gyro_bias_does_not_drift_cursor():
    rig = rel_rig()
    rig.hold(WandPose(0, 15), 0.3)
    pos = rig.backend.cursor_pos()
    for _ in range(60 * 60):  # one minute with a small uncorrected gyro bias
        rig.imu(WandPose(0, 15), extra_rate=(0.4, -0.3, 0.2))
    assert math.dist(rig.backend.cursor_pos(), pos) < 2.0


def test_recoil_click_does_not_move_relative_cursor():
    rig = rel_rig()
    rig.hold(WandPose(0, 15), 0.5)
    pos = rig.backend.cursor_pos()
    rig.send(rig.sim.button(Button.LEFT, ButtonAction.DOWN))
    for i in range(12):
        t = i / 60
        rig.imu(WandPose(0, 15 - 2.0 * math.exp(-t / 0.03) * math.sin(2 * math.pi * 14 * t)))
    assert math.dist(rig.backend.cursor_pos(), pos) < 6.0
    assert rig.backend.of_kind("button")[-1].args == ("left", True)


def test_gain_curve_shape():
    rp = RelativePointer(MotionSettings(still_threshold_dps=2.0))
    assert rp.gain_at(1.0) == 0.0
    assert 0.0 < rp.gain_at(3.0) < rp.gain_at(4.5) <= 0.36
    assert rp.gain_at(30.0) < rp.gain_at(120.0) == pytest.approx(1.6)


def _profile(cam_loo: float) -> CalibrationProfile:
    return CalibrationProfile(RayMapping(36.0, 21.0), CamMapping(), (0.0, 15.0), (0.5, 0.6, 0.12), (0.5, 0.3, 0.15),
                              "TEST", report={"cam_points": 9.0, "cam_loo_err_uv": cam_loo, "h_span_deg": 36.0,
                                              "v_span_deg": 21.0})


@pytest.mark.parametrize("loo,trusted", [(0.52, False), (0.08, True)])
def test_absolute_fusion_only_trusts_a_webcam_that_calibrated_well(loo, trusted, ckpt_dir):
    from wandpoint.ml.inference import FusionRuntime

    clock = SimClock()
    vision = FakeVision(clock, hand=Anchor(0.7, 0.2, 0.2, 0.75))  # something that is not the hand
    cfg = AppConfig()
    cfg.pointer.style = "absolute"
    rig = make_rig(cfg, vision=vision, clock=clock, profile=_profile(loo),
                   fusion=FusionRuntime(ckpt_dir / "fusion_pointer.pt", "torch"))
    rig.hold(WandPose(0, 15), 3.0)
    assert rig.engine.vision_trusted() is trusted
    moved = abs(rig.engine.drift[0]) + abs(rig.engine.parallax[0]) > 1e-4
    assert moved is trusted
    assert max(abs(v) for v in rig.engine.drift) <= engine_mod.DRIFT_LIMIT_UV


def test_everyday_recording_writes_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_mod, "AUTO_CHUNK_FRAMES", 300)
    monkeypatch.setattr(engine_mod, "AUTO_MIN_FRAMES", 60)
    saved = []
    rig = make_rig(auto_record_dir=tmp_path)
    rig.engine.on_auto_chunk = saved.append
    rig.hold(WandPose(0, 15), 6.0)  # 360 frames -> one full chunk + a partial one
    rig.send(rig.sim.button(Button.LEFT, ButtonAction.DOWN))
    rig.send(rig.sim.button(Button.LEFT, ButtonAction.UP))
    rig.hold(WandPose(0, 15), 1.0)
    rig.engine.on_phone_disconnected()
    deadline = time.perf_counter() + 10
    while len(saved) < 2 and time.perf_counter() < deadline:
        time.sleep(0.02)
    assert len(saved) == 2
    chunks = sorted((np.load(p) for p in saved), key=lambda z: len(z["t"]))
    assert [len(z["t"]) for z in chunks] == [120, 300]
    d = chunks[0]
    assert d["feat"].shape[1] == 14
    assert "event_kind" in d and list(d["event_kind"]) == ["button", "button"]
    assert not any(k in d for k in ("frame", "image", "jpeg"))
    assert rig.engine.cfg.pointer.mode is PointerMode.FUSED_NN


def test_simulated_phone_is_never_recorded(tmp_path):
    rig = make_rig(auto_record_dir=tmp_path)
    rig.engine.on_phone_hello({"type": "hello", "ua": "wandpoint-sim"})
    rig.hold(WandPose(0, 15), 2.0)
    rig.send(rig.sim.button(Button.LEFT, ButtonAction.DOWN))
    rig.engine.on_phone_disconnected()
    assert rig.engine.auto_recorder is not None and not rig.engine.auto_recorder.active
    assert not list(tmp_path.glob("*.npz*"))


def test_point_style_hand_tremor_keeps_cursor_still():
    rig = make_rig()  # point style is the default
    assert rig.engine.cfg.pointer.style == "point"
    rig.hold(WandPose(0, 15), 0.5)
    assert cursor_range_px(rig, 6.0, start_t=0.5) < 3.0


def _glide(rig, frm: WandPose, to: WandPose, seconds: float) -> None:
    n = max(int(seconds * 60), 1)
    for i in range(1, n + 1):
        s = i / n
        s = 10 * s**3 - 15 * s**4 + 6 * s**5
        rig.imu(WandPose(frm.yaw + (to.yaw - frm.yaw) * s, frm.pitch + (to.pitch - frm.pitch) * s))
    rig.hold(to, 0.3)


def test_point_style_stays_in_step_with_the_phone():
    """Slow precise moves may leave the cursor behind the phone; the next decisive move catches up,
    so the cursor never wanders away from where the phone points (what broke the air-mouse style)."""
    rig = make_rig()
    rig.hold(WandPose(0, 15), 0.3)
    u0, v0 = (c / d for c, d in zip(rig.backend.cursor_pos(), (W, H)))
    _glide(rig, WandPose(0, 15), WandPose(-4, 15), 4.0)  # careful 1 deg/s approach: precision gain
    lag_px = (u0 + 4 / 40) * W - rig.backend.cursor_pos()[0]
    assert lag_px > 150  # moved less than the phone did: fine control
    _glide(rig, WandPose(-4, 15), WandPose(-14, 11), 0.35)  # a quick, decisive move
    want = ((u0 + 14 / 40) * W, (v0 + 4 / 24) * H)
    assert math.dist(rig.backend.cursor_pos(), want) < 60


def test_point_style_reconnect_realigns_heading_but_keeps_calibrated_pitch():
    """iOS restarts its compass heading on every page load; pitch is gravity-referenced."""
    prof = CalibrationProfile(RayMapping(40.0, 24.0), CamMapping(), (0.0, 15.0), None, None, "fake")
    rig = make_rig(profile=prof)
    rig.engine.apply_profile(prof, anchor_now=False)  # loaded from disk at startup
    rig.engine.on_phone_connected({})
    rig.hold(WandPose(70.0, 15), 0.3)  # pointing at the centre, but the heading now reads 70 deg
    x0 = rig.backend.cursor_pos()[0]
    _glide(rig, WandPose(70.0, 15), WandPose(60.0, 21), 0.35)
    x, y = rig.backend.cursor_pos()
    assert x - x0 == pytest.approx(10 / 40 * W, abs=60)  # moved by the turn, not pinned to an edge
    assert y / H == pytest.approx(0.5 - 6 / 24, abs=0.03)  # absolute pitch from calibration


@pytest.mark.parametrize("convention", ["w3c", "webkit"])
def test_gyro_axis_order_is_detected_from_the_data(convention):
    """iPhone Safari reports rotationRate about device x/y/z, not the spec's z/x/y."""
    rig = make_rig()
    eng = rig.engine
    eng.on_phone_hello({"ua": "Mozilla/5.0 (Windows NT 10.0)"})  # prior: w3c
    rng = np.random.default_rng(3)

    def send(pose, prev):
        rig.clock.t += 1 / 60
        p = rig.sim.imu(pose)
        if convention == "webkit":
            a, b, g = p.rot
            p.rot = (b, g, a)  # what WebKit sends: rates about (x, y, z)
        p.recv_s = rig.clock.t
        eng.handle_packet(p)

    yaw = pitch = 0.0
    for i in range(400):  # wandering around the screen
        t = i / 60
        yaw = 15 * math.sin(2 * math.pi * 0.4 * t) + rng.normal(0, 0.05)
        pitch = 15 + 8 * math.sin(2 * math.pi * 0.27 * t + 1)
        send(WandPose(yaw, pitch), None)
    assert eng.gyro_axes.decided and eng.gyro_axes.convention == convention
    assert eng.gyro_axes.scores[convention] > 0.9


def test_gyro_axis_prior_comes_from_the_user_agent():
    check = GyroAxisCheck()
    rig = make_rig()
    rig.engine.on_phone_hello({"ua": "Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X)"})
    assert rig.engine.gyro_axes.convention == "webkit" and not check.decided


def test_settings_migration_moves_old_default_to_point_style():
    from wandpoint.config import SETTINGS_VERSION, migrate_settings

    v2 = {"settings_version": 2, "pointer": {"style": "relative"}}
    assert migrate_settings(v2)["pointer"]["style"] == "point"
    chosen = {"settings_version": 2, "pointer": {"style": "absolute"}}
    assert migrate_settings(chosen)["pointer"]["style"] == "absolute"
    assert migrate_settings({"settings_version": 2})["settings_version"] == SETTINGS_VERSION == 5
    v3 = {"settings_version": 3, "pointer": {"point_pull_deg": 2.5}}
    assert migrate_settings(v3)["pointer"]["point_pull_deg"] == 1.2
    tuned = {"settings_version": 3, "pointer": {"point_pull_deg": 4.0}}
    assert migrate_settings(tuned)["pointer"]["point_pull_deg"] == 4.0


def test_webcam_is_off_by_default_and_old_default_is_migrated():
    from wandpoint.config import migrate_settings

    assert AppConfig().vision.enabled is False
    assert migrate_settings({"settings_version": 4, "vision": {"enabled": True}})["vision"]["enabled"] is False


def test_webcam_off_hides_it_from_the_cursor(rig):
    """With no camera, the webcam-only estimator can't be chosen and the HUD is told to hide it."""
    eng = rig.engine
    assert not eng.vision_active()
    assert not eng.hud_command({"cmd": "set_mode", "mode": "WEBCAM_ONLY"})["ok"]
    assert eng.cfg.pointer.mode is PointerMode.FUSED_NN
    snap = eng.hud_snapshot()
    assert snap["vision"]["active"] is False and snap["settings"]["vision"] == {"enabled": False}


def test_turning_the_webcam_off_live_stops_using_it():
    clock = SimClock()
    rig = make_rig(vision=FakeVision(clock, hand=Anchor(0.5, 0.5, 0.2, 0.9)), clock=clock)
    eng = rig.engine
    assert eng.hud_command({"cmd": "set_mode", "mode": "WEBCAM_ONLY"})["ok"]
    assert eng.hud_command({"cmd": "set_setting", "section": "vision", "key": "enabled", "value": False})["ok"]
    assert not eng.vision_active() and eng.cfg.pointer.mode is PointerMode.FUSED_NN
    assert eng._vision_latest(clock.t) is None  # no more clutch vote or anchors from the camera


def test_point_style_quick_move_lands_where_the_phone_points():
    """A brisk (not flick-fast) 15 deg move: the cursor must arrive with the phone, not stop short
    (the v3 tuning landed ~105 px short here)."""
    rig = make_rig()
    rig.hold(WandPose(0, 15), 0.3)
    u0 = rig.backend.cursor_pos()[0] / W
    _glide(rig, WandPose(0, 15), WandPose(-15, 15), 1.0)  # ~15 deg/s average
    assert rig.backend.cursor_pos()[0] == pytest.approx((u0 + 15 / 40) * W, abs=60)


def _left(rig, action):
    rig.send(rig.sim.button(Button.LEFT, action))


def _left_presses(rig):
    return [e for e in rig.backend.of_kind("button") if e.args == ("left", True)]


def _double_tap_rig():
    rig = make_rig()
    rig.engine.double_click_s = 0.5  # the Windows default, independent of this machine's setting
    rig.hold(WandPose(0, 15), 0.5)
    first = rig.backend.cursor_pos()
    _left(rig, ButtonAction.DOWN)
    rig.hold(WandPose(0, 15), 0.08)
    _left(rig, ButtonAction.UP)
    rig.hold(WandPose(0, 15), 0.1)
    return rig, first


def test_double_tap_on_left_is_a_windows_double_click():
    """Windows pairs clicks only within ~4 px; the tap itself nudges the cursor further than that."""
    rig, first = _double_tap_rig()
    rig.backend.move_to(first[0] + 30, first[1] - 12)  # where the first tap's recoil left it
    _left(rig, ButtonAction.DOWN)
    assert len(_left_presses(rig)) == 2
    assert rig.backend.cursor_pos() == first  # second press lands exactly on the first
    for i in range(1, 6):  # the second tap's recoil can't drag it away while the finger is down
        rig.imu(WandPose(-0.6 * i, 15))
    assert rig.backend.cursor_pos() == first
    _left(rig, ButtonAction.UP)
    assert rig.engine.double_clicks == 1
    _glide(rig, WandPose(-3, 15), WandPose(-10, 15), 0.3)
    assert rig.backend.cursor_pos()[0] > first[0] + 200  # free again, no jump back


def test_double_click_drag_is_released_after_a_moment():
    rig, first = _double_tap_rig()
    _left(rig, ButtonAction.DOWN)
    rig.hold(WandPose(0, 15), 0.3)  # held past the double-click hold: a double-click-drag
    _glide(rig, WandPose(0, 15), WandPose(-8, 15), 0.3)
    assert rig.backend.cursor_pos()[0] > first[0] + 200
    assert rig.backend.buttons[MouseButton.LEFT]  # still held: the drag is live


@pytest.mark.parametrize("case", ["far", "slow"])
def test_separate_clicks_are_not_merged(case):
    rig, first = _double_tap_rig()
    if case == "far":
        rig.backend.move_to(first[0] + 300, first[1])  # a deliberate click on something else
    else:
        rig.hold(WandPose(0, 15), 0.6)  # slower than the double-click time
        rig.backend.move_to(first[0] + 30, first[1])
    moved = rig.backend.cursor_pos()
    _left(rig, ButtonAction.DOWN)
    assert rig.backend.cursor_pos() == moved
    assert rig.engine.double_clicks == 0
