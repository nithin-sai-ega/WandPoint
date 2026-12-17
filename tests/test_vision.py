"""Milestone 3: threaded capture + tracker on synthetic frames (and the real webcam when marked)."""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from wandpoint.config import VisionConfig
from wandpoint.vision.camera import CameraThread, SyntheticSource
from wandpoint.vision.tracker import ClassicTracker, SkinModel


def run_tracker(horizontal: bool, frames: int = 60):
    src, tr = SyntheticSource(horizontal=horizontal), ClassicTracker()
    res = None
    for _ in range(frames):
        ok, f = src.read()
        res, _ = tr.process(f, time.perf_counter())
    return res


def test_tracker_finds_moving_hand_and_phone_orientation():
    r = run_tracker(False)
    assert r.hand is not None and r.hand.conf > 0.5
    # Synthetic hand is at x ~0.6 of the unmirrored frame -> ~0.4 once mirrored.
    assert 0.25 < r.hand.x < 0.55 and 0.5 < r.hand.y < 0.85
    assert r.horizontal_vote < -0.3  # end-on portrait phone = horizontal sliver
    assert run_tracker(True).horizontal_vote > 0.2


def test_skin_model_rejects_neutral_colours():
    sm = SkinModel()
    patch = np.zeros((4, 4, 3), np.uint8)
    for bgr, expect in (((128, 128, 128), 0), ((250, 250, 250), 0), ((20, 20, 20), 0), ((120, 150, 205), 255)):
        patch[:] = bgr
        m = sm.mask(cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb))
        assert int(m[0, 0]) == expect, bgr


def test_static_skin_coloured_surface_is_ignored():
    tr = ClassicTracker()
    img = np.full((360, 640, 3), (70, 80, 90), np.uint8)
    cv2.rectangle(img, (200, 0), (330, 359), (60, 110, 170), -1)  # wooden door: static, full height
    res = None
    for _ in range(40):
        res, _ = tr.process(img.copy(), time.perf_counter())
    assert res.hand is None


def test_camera_thread_publishes_results_and_jpeg():
    frames = []
    cam = CameraThread(VisionConfig(), on_frame=lambda: frames.append(1), source_factory=lambda: SyntheticSource(fps=60))
    cam.start()
    try:
        deadline = time.perf_counter() + 5
        jpg = None
        while time.perf_counter() < deadline and (jpg is None or len(frames) < 20):
            jpg = cam.jpeg()
            time.sleep(0.05)
        r = cam.latest()
        assert r is not None and len(frames) >= 20
        assert jpg is not None and jpg[:2] == b"\xff\xd8"
        assert r.proc_ms < 30.0
        assert cam.stats()["backend"] == "classic"
    finally:
        cam.stop()


@pytest.mark.hardware
def test_real_webcam_runs_near_30fps():
    cam = CameraThread(VisionConfig())
    cam.start()
    try:
        time.sleep(5.0)
        st = cam.stats()
        assert st["error"] is None, st
        assert st["fps"] > 20, st
    finally:
        cam.stop()
