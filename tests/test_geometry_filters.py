import math

import numpy as np
import pytest

from wandpoint.filters import OneEuroFilter, RateMeter
from wandpoint.geometry import ray_from_orientation, ray_rates, rotation_matrix, tilt_features, wrap_deg
from wandpoint.sim import PhoneSimulator, WandPose, device_gravity


def test_ray_from_orientation_basics():
    assert ray_from_orientation(0.0, 0.0) == pytest.approx((0.0, 0.0), abs=1e-9)
    assert ray_from_orientation(30.0, 0.0)[0] == pytest.approx(30.0)
    assert ray_from_orientation(0.0, 20.0)[1] == pytest.approx(20.0)
    # Gamma (roll about the ray) never moves the ray.
    r = rotation_matrix(10.0, 15.0, 60.0)
    yaw, pitch = ray_from_orientation(10.0, 15.0)
    p = r[:, 1]
    assert math.degrees(math.asin(p[2])) == pytest.approx(pitch)


def test_equivalent_euler_representation_gives_same_ray():
    a, b, g = 40.0, 30.0, 100.0  # gamma beyond 90 -> iOS reports the flipped triple
    r1 = rotation_matrix(a, b, g)
    r2 = rotation_matrix(a + 180.0, 180.0 - b, g - 180.0)
    assert np.allclose(r1, r2, atol=1e-9)
    y1, p1 = ray_from_orientation(a, b)
    y2, p2 = ray_from_orientation(a + 180.0, 180.0 - b)
    assert wrap_deg(y1 - y2) == pytest.approx(0.0, abs=1e-6) and p1 == pytest.approx(p2)


@pytest.mark.parametrize("pitch", [0.0, 25.0, -15.0])
def test_ray_rates_match_finite_difference(pitch):
    sim = PhoneSimulator(rate_hz=200.0)
    poses = [WandPose(yaw=5 * math.sin(t / 50), pitch=pitch + 3 * math.cos(t / 40)) for t in range(40)]
    pkts = [sim.imu(p) for p in poses]
    for i in range(5, len(poses)):
        r = rotation_matrix(*pkts[i].ori)
        yr, pr, _ = ray_rates(r, pkts[i].rot)
        fd_y = (poses[i].yaw - poses[i - 1].yaw) * 200.0
        fd_p = (poses[i].pitch - poses[i - 1].pitch) * 200.0
        assert yr == pytest.approx(fd_y, abs=0.05 + 0.02 * abs(fd_y))
        assert pr == pytest.approx(fd_p, abs=0.05 + 0.02 * abs(fd_p))


def test_tilt_features_portrait_landscape_flat():
    portrait = tilt_features((0.0, 20.0, 0.0), device_gravity(WandPose(0, 20, 0)))
    assert portrait.landscape_deg == pytest.approx(0.0, abs=1e-6)
    land = tilt_features((0.0, 10.0, 85.0), device_gravity(WandPose(0, 10, 85)))
    assert land.landscape_deg > 75
    flat = tilt_features((0.0, 0.0, 0.0), device_gravity(WandPose(0, 0, 0)))
    assert flat.flat_tilt_deg == pytest.approx(0.0, abs=1e-6)
    # Gravity-only fallback (no orientation) agrees and is sign-agnostic.
    g = device_gravity(WandPose(0, 10, 85))
    alt = tilt_features(None, (-g[0], -g[1], -g[2]))
    assert alt.landscape_deg == pytest.approx(land.landscape_deg, abs=0.5)


def test_one_euro_smooths_still_and_tracks_motion():
    rng = np.random.default_rng(1)
    f = OneEuroFilter(min_cutoff=1.0, beta=8.0)
    still = [f(0.5 + rng.normal(0, 0.002), i / 60) for i in range(240)]
    assert np.std(still[60:]) < 0.0006  # strongly attenuated jitter
    f.reset()
    ramp = [f(i / 60 * 1.0, i / 60) for i in range(120)]  # 1 screen/s sweep
    lag = (119 / 60) - ramp[-1]
    assert 0 <= lag < 0.03  # < 30 ms-equivalent lag at speed


def test_rate_meter():
    m = RateMeter(tau_s=0.2)
    for i in range(200):
        m.tick(i / 60)
    assert m.hz == pytest.approx(60, rel=0.02)
