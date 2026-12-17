from wandpoint.clutch import Clutch, ClutchInput, ClutchState
from wandpoint.config import ClutchConfig


def run(clutch, seq, dt=1 / 60, t0=0.0, **kw):
    t = t0
    for land in seq:
        t += dt
        clutch.update(ClutchInput(t, land, kw.get("flat", 60.0), kw.get("gyro", 20.0), kw.get("acc", 0.3),
                                  kw.get("vote", 0.0)))
    return t


def fresh():
    c = Clutch(ClutchConfig())
    c.connect()
    return c


def test_landscape_pauses_after_debounce_and_resumes():
    c = fresh()
    t = run(c, [70.0] * 6)  # 100 ms < 150 ms debounce
    assert c.state is ClutchState.AIMING
    t = run(c, [70.0] * 6, t0=t)
    assert c.state is ClutchState.PAUSED_HORIZONTAL
    t = run(c, [45.0] * 30, t0=t)  # between thresholds: hysteresis keeps it paused
    assert c.state is ClutchState.PAUSED_HORIZONTAL
    run(c, [20.0] * 12, t0=t)
    assert c.state is ClutchState.AIMING


def test_fast_wrist_flick_does_not_pause():
    c = fresh()
    run(c, [10, 40, 75, 80, 60, 30, 10, 5] * 4)
    assert c.state is ClutchState.AIMING


def test_near_miss_tilt_does_not_pause():
    c = fresh()
    run(c, [48.0] * 120)
    assert c.state is ClutchState.AIMING


def test_vision_vote_shifts_threshold_only_slightly():
    c = fresh()
    run(c, [51.0] * 30, vote=1.0)  # engage threshold 55 - 6 = 49
    assert c.state is ClutchState.PAUSED_HORIZONTAL
    c = fresh()
    run(c, [57.0] * 30, vote=-1.0)  # 55 + 6 = 61
    assert c.state is ClutchState.AIMING


def test_flat_and_still_pauses_and_lift_resumes():
    c = fresh()
    t = run(c, [0.0] * 30, flat=3.0, gyro=0.2, acc=0.01)
    assert c.state is ClutchState.AIMING  # 500 ms < 600 ms
    t = run(c, [0.0] * 12, t0=t, flat=3.0, gyro=0.2, acc=0.01)
    assert c.state is ClutchState.PAUSED_FLAT
    run(c, [0.0], t0=t, flat=3.0, gyro=30.0, acc=0.5)
    assert c.state is ClutchState.AIMING


def test_handheld_flat_aim_with_tremor_does_not_pause():
    c = fresh()
    run(c, [0.0] * 240, flat=4.0, gyro=1.5, acc=0.08)
    assert c.state is ClutchState.AIMING


def test_disconnect():
    c = fresh()
    c.disconnect()
    assert c.state is ClutchState.DISCONNECTED
