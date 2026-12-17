import ctypes
import sys

import pytest

from wandpoint.desktop.hotkey import parse_hotkey
from wandpoint.desktop.monitors import Monitor, Rect, select_target
from wandpoint.desktop.win32_input import (
    INPUT, MouseButton, MouseController, RecordingMouseBackend, normalize_absolute,
)


def test_input_struct_size_matches_win32():
    assert ctypes.sizeof(INPUT) == (40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)


def test_normalize_absolute_virtual_desktop():
    vs = Rect(0, 0, 5760, 2160)
    assert normalize_absolute(0, 0, vs) == (0, 0)
    assert normalize_absolute(5759, 2159, vs) == (65535, 65535)
    x, _ = normalize_absolute(3840, 0, vs)
    assert x == round(3840 * 65535 / 5759)
    # Negative-origin desktops (monitor left of primary).
    assert normalize_absolute(-1920, 0, Rect(-1920, 0, 1920, 1080)) == (0, 0)


def test_controller_wheel_accumulates_fractions_and_releases_buttons():
    be = RecordingMouseBackend()
    mc = MouseController(be)
    for _ in range(10):
        mc.scroll(0.4, -0.25)
    wheel = sum(e.args[0] for e in be.of_kind("wheel"))
    hwheel = sum(e.args[0] for e in be.of_kind("hwheel"))
    assert wheel == 4 and hwheel == -2
    mc.press(MouseButton.LEFT)
    mc.press(MouseButton.LEFT)  # idempotent
    mc.press(MouseButton.RIGHT)
    mc.release_all()
    downs = [e for e in be.of_kind("button") if e.args[1]]
    ups = [e for e in be.of_kind("button") if not e.args[1]]
    assert len(downs) == 2 and len(ups) == 2 and not mc.held


def test_disabled_controller_sends_nothing():
    be = RecordingMouseBackend()
    mc = MouseController(be)
    mc.set_enabled(False)
    mc.move_to(10, 10)
    mc.press(MouseButton.LEFT)
    mc.scroll(500, 500)
    assert be.events == []


def test_select_target_monitor():
    lg = Monitor("\\\\.\\DISPLAY2", Rect(0, 0, 3840, 2160), Rect(0, 0, 3840, 2100), True, 144, 600, 340)
    lap = Monitor("\\\\.\\DISPLAY1", Rect(3840, 960, 5760, 2160), Rect(3840, 960, 5760, 2100), False, 120, 300, 190)
    assert select_target([lap, lg], "auto") == lg.rect
    assert select_target([lap, lg], "\\\\.\\display1") == lap.rect
    assert select_target([lap, lg], "primary") == lg.rect


def test_hotkey_parsing():
    assert parse_hotkey("ctrl+alt+w") == [0x11, 0x12, ord("W")]
    with pytest.raises(ValueError):
        parse_hotkey("ctrl+banana")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_real_monitor_enumeration():
    from wandpoint.desktop.monitors import enumerate_monitors, virtual_screen

    mons = enumerate_monitors()
    assert mons and any(m.primary for m in mons)
    vs = virtual_screen()
    for m in mons:
        assert vs.left <= m.rect.left and m.rect.right <= vs.right


@pytest.mark.hardware
@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_real_sendinput_moves_cursor_and_restores():
    from wandpoint.desktop.win32_input import Win32MouseBackend

    be = Win32MouseBackend()
    x0, y0 = be.cursor_pos()
    be.move_to(x0 + 40, y0 + 20)
    x1, y1 = be.cursor_pos()
    be.move_to(x0, y0)
    assert abs(x1 - (x0 + 40)) <= 1 and abs(y1 - (y0 + 20)) <= 1
