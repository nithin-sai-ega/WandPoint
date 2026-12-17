"""Personal training from everyday use: self-labelling, fine-tuning with an honest holdout,
background trainer, hot swap into the engine, and revert."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest

from wandpoint.config import AppConfig
from wandpoint.ml.inference import IntentRuntime
from wandpoint.ml.personal import PersonalTrainer, finetune, label_segment, load_segments
from wandpoint.protocol import Button, ButtonAction
from wandpoint.sim import WandPose

from conftest import make_rig, needs_checkpoints
from usersim import simulate_user


@pytest.fixture(scope="module")
def user_data(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("everyday")
    simulate_user(d, minutes=4.0, seed=3)
    return d


def test_everyday_use_labels_itself(user_data):
    segs = load_segments(sorted(user_data.glob("*.npz")))
    items = [label_segment(s) for s in segs]
    onsets = sum(len(it.onsets) for it in items)
    gate = np.concatenate([it.gate for it in items])
    state = np.concatenate([it.state for it in items])
    assert onsets > 80
    assert 0.02 < gate.mean() < 0.15  # recoil windows exist and are short
    assert (state == 1).any() and (state == 0).mean() > 0.6  # landscape pauses were labelled
    # The intended-rate target removes the jolt: inside recoil windows it is far calmer than raw.
    g = gate > 0
    raw = np.concatenate([it.raw for it in items])[g]
    tgt = np.concatenate([it.omega for it in items])[g]
    assert np.abs(tgt).mean() < 0.3 * np.abs(raw).mean()


def test_too_little_data_is_refused(tmp_path, user_data, ckpt_dir):
    one = sorted(user_data.glob("*.npz"))[:1]
    rep = finetune(ckpt_dir / "imu_intent_tcn.pt", one, tmp_path, min_minutes=3.0, export_onnx=False)
    assert not rep.accepted and "more minutes" in rep.reason
    assert not (tmp_path / "imu_intent_tcn.pt").exists()


def click_jolt_px(intent: IntentRuntime, style: str, seed: int = 9) -> float:
    """Mean peak cursor kick (px) caused by this user's thumb jolt over 20 clicks."""
    cfg = AppConfig()
    cfg.pointer.style = style
    rig = make_rig(cfg, intent=intent)
    rng = np.random.default_rng(seed)
    rig.hold(WandPose(0, 15), 0.8)
    total = 0.0
    for _ in range(20):
        rig.hold(WandPose(0, 15), rng.uniform(0.3, 0.6))
        pos = rig.backend.cursor_pos()
        rig.send(rig.sim.button(Button.LEFT, ButtonAction.DOWN))
        peak = 0.0
        for i in range(10):
            t = i / 60
            env = 3.5 * math.exp(-t / 0.035) * math.sin(2 * math.pi * 19.0 * t)
            rig.imu(WandPose(0.35 * env, 15 - env))
            peak = max(peak, math.dist(rig.backend.cursor_pos(), pos))
        rig.send(rig.sim.button(Button.LEFT, ButtonAction.UP))
        for _ in range(18):
            rig.imu(WandPose(0, 15))
            peak = max(peak, math.dist(rig.backend.cursor_pos(), pos))
        total += peak
    return total / 20


@needs_checkpoints
def test_finetune_learns_this_users_jolt(tmp_path, user_data, ckpt_dir):
    base = ckpt_dir / "imu_intent_tcn.pt"
    rep = finetune(base, sorted(user_data.glob("*.npz")), tmp_path, export_onnx=False)
    assert rep.accepted, rep.reason
    assert rep.after["recoil_rmse_dps"] < 0.5 * rep.before["recoil_rmse_dps"]
    assert rep.after["score"] < rep.before["score"]
    assert rep.synth_after["gate_f1"] > 0.8  # nothing forgotten
    assert rep.still_threshold_dps is not None and 1.0 <= rep.still_threshold_dps <= 4.0
    personal = tmp_path / "imu_intent_tcn.pt"
    assert personal.exists() and list((tmp_path / "history").glob("*.pt"))
    # What the user actually feels: the cursor kick from a click, before vs after. In absolute style
    # the jolt shows directly; relative style's dead zone + gate already hide it with either model.
    before = click_jolt_px(IntentRuntime(base, "torch"), "absolute")
    after = click_jolt_px(IntentRuntime(personal, "torch"), "absolute")
    assert after < 0.7 * before
    assert click_jolt_px(IntentRuntime(personal, "torch"), "relative") < 2.0


@needs_checkpoints
def test_background_trainer_swaps_and_reverts(tmp_path, user_data, ckpt_dir):
    base = ckpt_dir / "imu_intent_tcn.pt"
    swapped: list[Path] = []
    thresholds: list[float] = []
    files = sorted(user_data.glob("*.npz"))
    tr = PersonalTrainer(base, on_model=swapped.append, on_still_threshold=thresholds.append, auto=True,
                         min_new_minutes=3.0, files=lambda: files, out_dir=tmp_path)
    assert tr.new_minutes() > 3.0
    tr.notify_new_data()  # enough new data -> starts on its own
    assert tr.running
    assert not tr.trigger()["ok"]  # never two at once
    deadline = time.perf_counter() + 120
    while tr.running and time.perf_counter() < deadline:
        time.sleep(0.1)
    assert swapped == [tmp_path / "imu_intent_tcn.pt"] and thresholds
    st = tr.status()
    assert st["active"] and st["last_accepted"] and (tmp_path / "personal.json").exists()
    assert tr.new_minutes() == 0.0  # nothing new since the run
    assert tr.revert()["ok"]
    assert swapped[-1] == base and not (tmp_path / "imu_intent_tcn.pt").exists()
    assert not tr.revert()["ok"]


@needs_checkpoints
def test_engine_hot_swap_and_auto_threshold(ckpt_dir):
    rig = make_rig()
    rig.hold(WandPose(0, 15), 0.2)
    rt = IntentRuntime(ckpt_dir / "imu_intent_tcn.pt", "torch")
    rig.engine.replace_intent(rt)
    rig.hold(WandPose(0, 15), 0.2)
    assert rig.engine.intent is rt and rig.engine.intent_out is not None
    rig.engine.apply_auto_still_threshold(1.4)
    assert rig.engine.cfg.pointer.still_threshold_dps == 1.4
    assert rig.engine.traces[rig.engine.cfg.pointer.mode].rel.s.still_threshold_dps == 1.4
    rig.engine.hud_command({"cmd": "set_setting", "section": "pointer", "key": "still_threshold_dps", "value": 2.5})
    rig.engine.apply_auto_still_threshold(1.1)  # a manual choice wins from now on
    assert rig.engine.cfg.pointer.still_threshold_dps == 2.5
