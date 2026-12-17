"""Synthetic phone: produces protocol-exact packets from a scripted wand trajectory.

Used by the integration tests and by ``wandpoint simulate-phone`` to exercise a
running server end to end without an iPhone.
"""

from __future__ import annotations

import asyncio
import math
import ssl
import time
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from wandpoint.protocol import (
    Button, ButtonAction, ButtonPacket, ImuFlags, ImuPacket, PingPacket, ScrollPacket, ScrollPhase,
)

G = 9.81


@dataclass
class WandPose:
    yaw: float  # deg, counter-clockwise positive (alpha)
    pitch: float  # deg (beta)
    roll: float = 0.0  # deg (gamma)


def device_gravity(pose: WandPose) -> tuple[float, float, float]:
    """accelerationIncludingGravity in the device frame for a phone at rest (W3C sign convention)."""
    b, g = math.radians(pose.pitch), math.radians(pose.roll)
    up = (-math.cos(b) * math.sin(g), math.sin(b), math.cos(b) * math.cos(g))
    return up[0] * G, up[1] * G, up[2] * G


class PhoneSimulator:
    """Generates IMU packets for a pose trajectory; rotation rates are differentiated from the poses."""

    def __init__(self, rate_hz: float = 60.0, gyro_noise_dps: float = 0.0, seed: int = 0) -> None:
        self.rate = rate_hz
        self.seq = 0
        self.t_ms = 1000.0
        self.flags = ImuFlags.ORIENTATION_VALID
        self.prev: WandPose | None = None
        self.noise = gyro_noise_dps
        self.rng = np.random.default_rng(seed)

    def _next_seq(self) -> int:
        self.seq = (self.seq + 1) & 0xFFFF
        return self.seq

    def imu(self, pose: WandPose, extra_rate: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> ImuPacket:
        dt = 1.0 / self.rate
        self.t_ms += dt * 1000.0
        if self.prev is None:
            rates = (0.0, 0.0, 0.0)
        else:
            # rotationRate (alpha=z, beta=x, gamma=y). For small roll, yaw rate ~ about z, pitch rate ~ about x.
            dyaw = ((pose.yaw - self.prev.yaw + 180) % 360 - 180) / dt
            dpitch = (pose.pitch - self.prev.pitch) / dt
            droll = (pose.roll - self.prev.roll) / dt
            b = math.radians(pose.pitch)
            rates = (dyaw * math.cos(b), dpitch, droll + dyaw * math.sin(b))
        n = self.rng.normal(0.0, self.noise, 3) if self.noise > 0 else np.zeros(3)
        rot = (rates[0] + extra_rate[0] + n[0], rates[1] + extra_rate[1] + n[1], rates[2] + extra_rate[2] + n[2])
        self.prev = pose
        return ImuPacket(
            flags=self.flags, seq=self._next_seq(), t_ms=self.t_ms,
            acc=(0.0, 0.0, 0.0), acc_g=device_gravity(pose), rot=rot, interval_ms=dt * 1000.0,
            ori=(pose.yaw % 360.0, pose.pitch, pose.roll),
        )

    def button(self, button: Button, action: ButtonAction) -> ButtonPacket:
        if button is Button.LEFT:
            self.flags = self.flags | ImuFlags.LEFT_DOWN if action is ButtonAction.DOWN else self.flags & ~ImuFlags.LEFT_DOWN
        if button is Button.RIGHT:
            self.flags = self.flags | ImuFlags.RIGHT_DOWN if action is ButtonAction.DOWN else self.flags & ~ImuFlags.RIGHT_DOWN
        return ButtonPacket(button, action, self._next_seq(), self.t_ms)

    def scroll(self, phase: ScrollPhase, dx: float = 0.0, dy: float = 0.0) -> ScrollPacket:
        if phase is ScrollPhase.BEGIN:
            self.flags |= ImuFlags.SCROLL_TOUCH
        elif phase in (ScrollPhase.MOMENTUM_END, ScrollPhase.CANCEL):
            self.flags &= ~ImuFlags.SCROLL_TOUCH
        return ScrollPacket(phase, self._next_seq(), self.t_ms, dx, dy)

    def ping(self, rtt: float = 0.0) -> PingPacket:
        return PingPacket(self._next_seq(), self.t_ms, rtt)


def demo_script(seconds: float = 12.0, rate: float = 60.0) -> Iterator[tuple[str, WandPose | tuple]]:
    """A figure-eight sweep with a click, a scroll and a landscape pause."""
    n = int(seconds * rate)
    for i in range(n):
        t = i / rate
        pose = WandPose(yaw=12 * math.sin(0.6 * t), pitch=15 + 7 * math.sin(1.2 * t))
        if 6.0 < t < 7.5:
            pose.roll = min(80.0, (t - 6.0) * 300.0) if t < 7.0 else max(0.0, 80.0 - (t - 7.0) * 300.0)
        yield "imu", pose
        if abs(t - 3.0) < 0.5 / rate:
            yield "button", (Button.LEFT, ButtonAction.DOWN)
        if abs(t - 3.1) < 0.5 / rate:
            yield "button", (Button.LEFT, ButtonAction.UP)
        if abs(t - 4.0) < 0.5 / rate:
            yield "scroll", (ScrollPhase.BEGIN, 0.0, 0.0)
        if 4.0 < t < 4.5:
            yield "scroll", (ScrollPhase.MOVE, 0.0, -6.0)
        if abs(t - 4.5) < 0.5 / rate:
            yield "scroll", (ScrollPhase.END, 0.0, 0.0)
            yield "scroll", (ScrollPhase.MOMENTUM_END, 0.0, 0.0)


async def run_simulated_phone(url: str, ssl_ctx: ssl.SSLContext | None, seconds: float = 12.0) -> dict[str, float]:
    import aiohttp

    sim = PhoneSimulator()
    sent = 0
    rtts: list[float] = []
    async with aiohttp.ClientSession() as session:
        async with session.ws_connect(url, ssl=ssl_ctx if ssl_ctx is not None else False) as ws:
            await ws.send_str('{"type":"hello","ua":"wandpoint-sim"}')
            period = 1.0 / sim.rate
            next_t = time.perf_counter()
            for kind, payload in demo_script(seconds, sim.rate):
                if kind == "imu":
                    await ws.send_bytes(sim.imu(payload).encode())  # type: ignore[arg-type]
                    sent += 1
                    if sent % 30 == 0:
                        t0 = time.perf_counter()
                        await ws.send_bytes(sim.ping(rtts[-1] if rtts else 0.0).encode())
                        msg = await ws.receive(timeout=2.0)
                        while msg.type == aiohttp.WSMsgType.TEXT:
                            msg = await ws.receive(timeout=2.0)
                        rtts.append((time.perf_counter() - t0) * 1000.0)
                    next_t += period
                    await asyncio.sleep(max(0.0, next_t - time.perf_counter()))
                elif kind == "button":
                    await ws.send_bytes(sim.button(*payload).encode())  # type: ignore[misc]
                else:
                    await ws.send_bytes(sim.scroll(*payload).encode())  # type: ignore[misc]
    return {"imu_packets": float(sent), "rtt_ms_mean": float(np.mean(rtts)) if rtts else 0.0}
