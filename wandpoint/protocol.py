"""Compact little-endian binary telemetry protocol (phone <-> server).

Every binary frame starts with a one-byte message type. Layouts (``struct``):

IMU    0x01  <BBHd13f  64 bytes
       type, flags, seq, t_ms,
       acc xyz (m/s^2, gravity removed), acc_g xyz (m/s^2, with gravity),
       rot alpha/beta/gamma (deg/s, about device z/x/y), interval_ms,
       orientation alpha/beta/gamma (deg)
BUTTON 0x02  <BBBBHd   14 bytes   type, button, action, reserved, seq, t_ms
SCROLL 0x03  <BBHdff   20 bytes   type, phase, seq, t_ms, dx_px, dy_px
PING   0x04  <BBHdf    16 bytes   type, reserved, seq, t_ms, last_rtt_ms
PONG   0x84  <BBHdd    20 bytes   type, reserved, seq, echoed t_ms, server_ms

``t_ms`` is the phone's monotonic ``performance.now()``. The JS encoder lives
in ``web_client/app.js`` and must stay byte-compatible with this module.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum, IntFlag


class MsgType(IntEnum):
    IMU = 0x01
    BUTTON = 0x02
    SCROLL = 0x03
    PING = 0x04
    PONG = 0x84


class ImuFlags(IntFlag):
    NONE = 0
    LEFT_DOWN = 1 << 0
    RIGHT_DOWN = 1 << 1
    DRAG_LOCK = 1 << 2
    SCROLL_TOUCH = 1 << 3
    ORIENTATION_VALID = 1 << 4
    CALIBRATING = 1 << 5


class Button(IntEnum):
    LEFT = 1
    RIGHT = 2
    DRAG_LOCK = 3
    RECENTER = 4


class ButtonAction(IntEnum):
    DOWN = 1
    UP = 2
    TOGGLE_ON = 3
    TOGGLE_OFF = 4
    PRESS = 5  # momentary command (e.g. recenter)


class ScrollPhase(IntEnum):
    BEGIN = 1
    MOVE = 2
    END = 3  # finger lifted; momentum may follow
    MOMENTUM = 4
    MOMENTUM_END = 5
    CANCEL = 6


IMU_STRUCT = struct.Struct("<BBHd13f")
BUTTON_STRUCT = struct.Struct("<BBBBHd")
SCROLL_STRUCT = struct.Struct("<BBHdff")
PING_STRUCT = struct.Struct("<BBHdf")
PONG_STRUCT = struct.Struct("<BBHdd")

assert IMU_STRUCT.size == 64
assert BUTTON_STRUCT.size == 14
assert SCROLL_STRUCT.size == 20
assert PING_STRUCT.size == 16
assert PONG_STRUCT.size == 20


@dataclass(slots=True)
class ImuPacket:
    flags: ImuFlags
    seq: int
    t_ms: float
    acc: tuple[float, float, float]
    acc_g: tuple[float, float, float]
    rot: tuple[float, float, float]  # (alpha, beta, gamma) rates, deg/s
    interval_ms: float
    ori: tuple[float, float, float]  # (alpha, beta, gamma), deg
    recv_s: float = 0.0  # server perf_counter at receipt

    def encode(self) -> bytes:
        return IMU_STRUCT.pack(
            MsgType.IMU, int(self.flags), self.seq & 0xFFFF, self.t_ms,
            *self.acc, *self.acc_g, *self.rot, self.interval_ms, *self.ori,
        )


@dataclass(slots=True)
class ButtonPacket:
    button: Button
    action: ButtonAction
    seq: int
    t_ms: float
    recv_s: float = 0.0

    def encode(self) -> bytes:
        return BUTTON_STRUCT.pack(MsgType.BUTTON, int(self.button), int(self.action), 0, self.seq & 0xFFFF, self.t_ms)


@dataclass(slots=True)
class ScrollPacket:
    phase: ScrollPhase
    seq: int
    t_ms: float
    dx: float
    dy: float
    recv_s: float = 0.0

    def encode(self) -> bytes:
        return SCROLL_STRUCT.pack(MsgType.SCROLL, int(self.phase), self.seq & 0xFFFF, self.t_ms, self.dx, self.dy)


@dataclass(slots=True)
class PingPacket:
    seq: int
    t_ms: float
    last_rtt_ms: float
    recv_s: float = 0.0

    def encode(self) -> bytes:
        return PING_STRUCT.pack(MsgType.PING, 0, self.seq & 0xFFFF, self.t_ms, self.last_rtt_ms)


Packet = ImuPacket | ButtonPacket | ScrollPacket | PingPacket


class ProtocolError(ValueError):
    pass


def decode(data: bytes, recv_s: float = 0.0) -> Packet:
    if not data:
        raise ProtocolError("empty frame")
    kind = data[0]
    try:
        if kind == MsgType.IMU:
            v = IMU_STRUCT.unpack(data)
            return ImuPacket(
                flags=ImuFlags(v[1]), seq=v[2], t_ms=v[3],
                acc=(v[4], v[5], v[6]), acc_g=(v[7], v[8], v[9]), rot=(v[10], v[11], v[12]),
                interval_ms=v[13], ori=(v[14], v[15], v[16]), recv_s=recv_s,
            )
        if kind == MsgType.BUTTON:
            v = BUTTON_STRUCT.unpack(data)
            return ButtonPacket(Button(v[1]), ButtonAction(v[2]), v[4], v[5], recv_s)
        if kind == MsgType.SCROLL:
            v = SCROLL_STRUCT.unpack(data)
            return ScrollPacket(ScrollPhase(v[1]), v[2], v[3], v[4], v[5], recv_s)
        if kind == MsgType.PING:
            v = PING_STRUCT.unpack(data)
            return PingPacket(v[2], v[3], v[4], recv_s)
    except struct.error as exc:
        raise ProtocolError(f"bad length {len(data)} for type 0x{kind:02x}") from exc
    except ValueError as exc:
        raise ProtocolError(str(exc)) from exc
    raise ProtocolError(f"unknown message type 0x{kind:02x}")


def encode_pong(seq: int, echoed_t_ms: float, server_ms: float) -> bytes:
    return PONG_STRUCT.pack(MsgType.PONG, 0, seq & 0xFFFF, echoed_t_ms, server_ms)
