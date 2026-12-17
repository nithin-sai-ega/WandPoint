"""Milestone 2: engine behaviour with the recording mouse backend (no real cursor)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from wandpoint.clutch import ClutchState
from wandpoint.config import AppConfig, PointerMode
from wandpoint.desktop.win32_input import MouseButton
from wandpoint.protocol import Button, ButtonAction, ScrollPhase
from wandpoint.sim import WandPose
from wandpoint.vision.types import Anchor

from conftest import FakeVision, SimClock, make_rig, needs_checkpoints


def last_xy(rig):
    return rig.backend.of_kind("move")[-1].args


def test_aiming_direction_and_center(rig):
    rig.hold(WandPose(0, 15), 0.3)
    rig.engine.recenter()
    x0, y0 = last_xy(rig)
    assert (x0, y0) == pytest.approx((3839 / 2, 2159 / 2), abs=1)
    rig.hold(WandPose(-8, 15), 0.6)  # turn right (yaw decreases)
    x1, _ = last_xy(rig)
    assert x1 > x0 + 400
    rig.hold(WandPose(-8, 20), 0.6)  # tilt up
    _, y2 = last_xy(rig)
    assert y2 < y0 - 200


def test_landscape_pause_blocks_motion_and_resumes_without_jump(rig):
    rig.hold(WandPose(0, 15), 0.3)
    for i in range(12):  # rotate toward landscape
        rig.imu(WandPose(0, 15, roll=i * 7.0))
    rig.hold(WandPose(0, 15, roll=80), 0.3)
    assert rig.engine.clutch.state is ClutchState.PAUSED_HORIZONTAL
    n_moves = len(rig.backend.of_kind("move"))
    for i in range(30):  # big sweep while paused
        rig.imu(WandPose(-i, 10, roll=80))
    assert len(rig.backend.of_kind("move")) == n_moves
    pos_before = rig.backend.cursor_pos()
    for i in range(12):
        rig.imu(WandPose(-30, 10, roll=80 - i * 7.0))
    rig.hold(WandPose(-30, 10), 0.3)
    assert rig.engine.clutch.state is ClutchState.AIMING
    first_after = rig.backend.of_kind("move")[n_moves].args
    assert math.dist(first_after, pos_before) < 3.0  # no jump on re-engage


def test_clicks_blocked_while_paused_horizontal_and_released_on_pause(rig):
    rig.hold(WandPose(0, 15), 0.2)
    rig.send(rig.sim.button(Button.DRAG_LOCK, ButtonAction.TOGGLE_ON))
    assert rig.backend.buttons[MouseButton.LEFT]
    rig.hold(WandPose(0, 15, roll=80), 0.4)
    assert rig.engine.clutch.state is ClutchState.PAUSED_HORIZONTAL
    assert not any(rig.backend.buttons.values()), "pause must release held buttons"
    before = len(rig.backend.of_kind("button"))
    rig.send(rig.sim.button(Button.LEFT, ButtonAction.DOWN))
    rig.send(rig.sim.button(Button.LEFT, ButtonAction.UP))
    assert len(rig.backend.of_kind("button")) == before


def test_click_and_drag_lock(rig):
    rig.hold(WandPose(0, 15), 0.2)
    rig.send(rig.sim.button(Button.LEFT, ButtonAction.DOWN))
    rig.send(rig.sim.button(Button.LEFT, ButtonAction.UP))
    rig.send(rig.sim.button(Button.RIGHT, ButtonAction.DOWN))
    rig.send(rig.sim.button(Button.RIGHT, ButtonAction.UP))
    ev = [e.args for e in rig.backend.of_kind("button")]
    assert ev == [("left", True), ("left", False), ("right", True), ("right", False)]
    rig.send(rig.sim.button(Button.DRAG_LOCK, ButtonAction.TOGGLE_ON))
    rig.send(rig.sim.button(Button.LEFT, ButtonAction.UP))  # stray up must not release a locked drag
    assert rig.backend.buttons[MouseButton.LEFT]
    rig.send(rig.sim.button(Button.DRAG_LOCK, ButtonAction.TOGGLE_OFF))
    assert not any(rig.backend.buttons.values())


def test_scroll_natural_and_freezes_cursor(rig):
    rig.hold(WandPose(0, 15), 0.2)
    rig.send(rig.sim.scroll(ScrollPhase.BEGIN))
    moves = len(rig.backend.of_kind("move"))
    for i in range(20):
        rig.imu(WandPose(-i * 0.5, 15))  # wand drifts while thumb scrolls
        rig.send(rig.sim.scroll(ScrollPhase.MOVE, 0.0, -10.0))  # finger moves up
    assert len(rig.backend.of_kind("move")) == moves, "cursor frozen while scrolling"
    wheel = sum(e.args[0] for e in rig.backend.of_kind("wheel"))
    assert wheel < 0  # natural: finger up -> content up -> scroll down (negative wheel)
    pos = rig.backend.cursor_pos()
    rig.send(rig.sim.scroll(ScrollPhase.END))
    rig.send(rig.sim.scroll(ScrollPhase.MOMENTUM_END))
    rig.imu(WandPose(-9.5, 15))  # same pose as when frozen
    assert math.dist(last_xy(rig), pos) < 3.0  # resumes from where it was frozen


def test_standard_scroll_direction():
    cfg = AppConfig()
    cfg.scroll.natural = False
    rig = make_rig(cfg)
    rig.hold(WandPose(0, 15), 0.1)
    rig.send(rig.sim.scroll(ScrollPhase.BEGIN))
    rig.send(rig.sim.scroll(ScrollPhase.MOVE, 20.0, -10.0))
    assert rig.backend.of_kind("wheel")[-1].args[0] > 0
    assert rig.backend.of_kind("hwheel")[-1].args[0] > 0


def test_flat_on_desk_pauses_but_allows_scroll_and_click(rig):
    rig.hold(WandPose(0, 0), 1.0)  # perfectly still and flat
    assert rig.engine.clutch.state is ClutchState.PAUSED_FLAT
    rig.send(rig.sim.scroll(ScrollPhase.BEGIN))
    rig.send(rig.sim.scroll(ScrollPhase.MOVE, 0.0, 15.0))
    assert rig.backend.of_kind("wheel")
    rig.send(rig.sim.button(Button.LEFT, ButtonAction.DOWN))
    assert rig.backend.of_kind("button")


def test_disconnect_releases_buttons(rig):
    rig.hold(WandPose(0, 15), 0.1)
    rig.send(rig.sim.button(Button.LEFT, ButtonAction.DOWN))
    rig.engine.on_phone_disconnected()
    assert not any(rig.backend.buttons.values())
    assert rig.engine.clutch.state is ClutchState.DISCONNECTED


def test_output_toggle_and_mode_switch_without_jump(rig):
    rig.hold(WandPose(0, 15), 0.3)
    rig.engine.set_output(False)
    n = len(rig.backend.events)
    rig.hold(WandPose(-5, 15), 0.2)
    assert len(rig.backend.events) == n
    rig.engine.set_output(True)
    rig.hold(WandPose(-5, 15), 0.1)
    pos = rig.backend.cursor_pos()
    assert rig.engine.hud_command({"cmd": "set_mode", "mode": "IMU_ONLY"})["ok"]
    rig.imu(WandPose(-5, 15))
    assert math.dist(last_xy(rig), pos) < 3.0


def recoil_displacement(mode: PointerMode, intent=None) -> float:
    cfg = AppConfig()
    cfg.pointer.mode = mode
    rig = make_rig(cfg, intent=intent)
    rig.hold(WandPose(0, 15), 0.6)
    base = np.array(last_xy(rig))
    rig.send(rig.sim.button(Button.LEFT, ButtonAction.DOWN))
    worst = 0.0
    rng = np.random.default_rng(3)
    for i in range(12):  # 200 ms thumb-tap impulse: damped pitch oscillation
        t = i / 60
        dip = -2.0 * math.exp(-t / 0.03) * math.sin(2 * math.pi * 14 * t)
        rig.imu(WandPose(0.3 * dip * rng.normal(), 15 + dip))
        worst = max(worst, float(np.linalg.norm(np.array(last_xy(rig)) - base)))
    return worst


def test_recoil_gate_heuristic_beats_imu_only():
    raw = recoil_displacement(PointerMode.IMU_ONLY)
    fused = recoil_displacement(PointerMode.FUSED_NN)
    assert fused < raw * 0.5


@needs_checkpoints
def test_recoil_gate_neural_beats_imu_only(ckpt_dir):
    from wandpoint.ml.inference import IntentRuntime

    raw = recoil_displacement(PointerMode.IMU_ONLY)
    fused = recoil_displacement(PointerMode.FUSED_NN, intent=IntentRuntime(ckpt_dir / "imu_intent_tcn.pt", "torch"))
    assert fused < raw * 0.5


def test_webcam_only_follows_hand():
    clock = SimClock()
    vision = FakeVision(clock, hand=Anchor(0.5, 0.6, 0.12, 0.9))
    cfg = AppConfig()
    cfg.pointer.mode = PointerMode.WEBCAM_ONLY
    rig = make_rig(cfg, vision=vision, clock=clock)
    rig.hold(WandPose(0, 15), 0.2)
    rig.engine.recenter()
    x0, _ = last_xy(rig)
    vision.hand = Anchor(0.6, 0.6, 0.12, 0.9)
    rig.hold(WandPose(0, 15), 0.5)
    assert last_xy(rig)[0] > x0 + 300
    snap = rig.engine.hud_snapshot()
    assert snap["vision"]["hand"]["conf"] == pytest.approx(0.9)
    assert snap["traces"]["WEBCAM_ONLY"][0] > 0.55


def test_hud_settings_validation(rig):
    assert not rig.engine.hud_command({"cmd": "set_setting", "section": "clutch", "key": "landscape_release_deg", "value": 80})["ok"]
    assert rig.engine.hud_command({"cmd": "set_setting", "section": "clutch", "key": "landscape_engage_deg", "value": 60})["ok"]
    assert rig.engine.cfg.clutch.landscape_engage_deg == 60
    assert not rig.engine.hud_command({"cmd": "set_setting", "section": "server", "key": "https_port", "value": 1})["ok"]
    snap = rig.engine.hud_snapshot()
    assert set(snap["traces"]) == {"FUSED_NN", "IMU_ONLY", "WEBCAM_ONLY"}
    assert snap["latency"]["e2e_est_ms"] >= 0
