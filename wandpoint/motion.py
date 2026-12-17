"""Relative air-mouse transfer function: tremor filter -> stillness dead zone -> pointer acceleration.

Absolute pointing ("the cursor is wherever the phone points") multiplies every bit of hand sway by
the screen's pixels-per-degree (about 80 px/deg on a 32" 4K monitor at arm's length), and it needs
an absolute yaw reference that iOS motion data slowly loses. Relative pointing integrates angular
*velocity* instead, the way commercial gyro air mice do:

1. A speed-adaptive low-pass on the angular rate: about 2 Hz when the hand is nearly still, which
   removes 8-12 Hz physiological tremor, opening to about 12 Hz during fast moves so there is no lag.
2. A soft dead zone below the user's hover speed, so a hand holding still produces no cursor
   motion at all, with a smooth knee instead of a sticky step. The stillness decision uses a
   second filter stage (steeper tremor roll-off) while the motion itself uses the faster first
   stage, so hold-still is rock solid without adding lag to real moves.
3. Pointer acceleration: slow turns get a precision gain (fine control on small targets), fast
   flicks a boost (cross the 4K screen with a small wrist turn).
4. The cursor is clamped at the screen edge. Pushing past an edge simply re-centres the mapping
   (edge slip), so slow gyro drift can never accumulate into a growing offset.
5. Optional pointing pull ("point" style): given where the phone actually points, every quick,
   decisive move bleeds off the gap between cursor and pointing direction. Holding still and slow
   precise moves are never pulled, so they keep the lock and the fine control, but the cursor can't
   wander away from the phone the way a pure air mouse does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def _alpha(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff_hz, 1e-6))
    return 1.0 / (1.0 + tau / max(dt, 1e-6))


@dataclass
class MotionSettings:
    span_x_deg: float = 40.0  # wrist yaw that crosses the screen width at gain 1.0
    span_y_deg: float = 24.0
    still_threshold_dps: float = 2.0  # below this filtered speed the cursor holds still
    precision_gain: float = 0.35  # gain for slow, careful moves
    fast_gain: float = 1.6  # gain for quick flicks
    slow_speed_dps: float = 6.0  # precision gain applies up to here...
    fast_speed_dps: float = 90.0  # ...rising to fast_gain by here
    min_cutoff_hz: float = 2.0  # rate filter cutoff when nearly still
    max_cutoff_hz: float = 12.0  # rate filter cutoff during fast moves
    open_speed_dps: float = 40.0  # speed at which the filter is fully open
    pull_deg: float = 0.0  # point style: each this many degrees of quick turning removes ~63% of the gap
    pull_start_dps: float = 8.0  # no pull below this speed (precise moves stay relative)
    pull_full_dps: float = 30.0  # full pull from this speed


class RelativePointer:
    """Integrates (yaw_rate, pitch_rate) in deg/s into a clamped normalised cursor position."""

    def __init__(self, settings: MotionSettings | None = None) -> None:
        self.s = settings or MotionSettings()
        self.uv = (0.5, 0.5)
        self.rate = (0.0, 0.0)  # filtered angular rate (deg/s)
        self._rate2 = (0.0, 0.0)  # second stage, used only to decide stillness
        self._speed_lp = 0.0  # slow speed estimate that sets the filter cutoff
        self.speed = 0.0
        self.gain = 0.0

    def configure(self, settings: MotionSettings) -> None:
        self.s = settings

    def reset(self, uv: tuple[float, float]) -> None:
        self.uv = (min(max(uv[0], 0.0), 1.0), min(max(uv[1], 0.0), 1.0))
        self.rate = (0.0, 0.0)
        self._rate2 = (0.0, 0.0)
        self._speed_lp = 0.0
        self.speed = 0.0
        self.gain = 0.0

    def gain_at(self, speed_dps: float) -> float:
        s = self.s
        th = max(s.still_threshold_dps, 1e-3)
        knee = smoothstep((speed_dps - th) / th)  # 0 below th, full by 2*th
        accel = smoothstep((speed_dps - s.slow_speed_dps) / max(s.fast_speed_dps - s.slow_speed_dps, 1e-3))
        return knee * (s.precision_gain + (s.fast_gain - s.precision_gain) * accel)

    def step(
        self, yaw_rate: float, pitch_rate: float, dt: float, target: tuple[float, float] | None = None,
    ) -> tuple[float, float]:
        s = self.s
        dt = min(max(dt, 1e-4), 0.1)
        raw_speed = math.hypot(yaw_rate, pitch_rate)
        # The cutoff follows a slow (3 Hz) speed estimate so tremor alone cannot open the filter.
        self._speed_lp += _alpha(3.0, dt) * (raw_speed - self._speed_lp)
        cutoff = s.min_cutoff_hz + (s.max_cutoff_hz - s.min_cutoff_hz) * smoothstep(self._speed_lp / s.open_speed_dps)
        a = _alpha(cutoff, dt)
        ry = self.rate[0] + a * (yaw_rate - self.rate[0])
        rp = self.rate[1] + a * (pitch_rate - self.rate[1])
        self.rate = (ry, rp)
        r2 = (self._rate2[0] + a * (ry - self._rate2[0]), self._rate2[1] + a * (rp - self._rate2[1]))
        self._rate2 = r2
        self.speed = math.hypot(*r2)
        self.gain = self.gain_at(self.speed)
        # Yaw increases when turning left and pitch when tilting up: both move the cursor negatively.
        du = -ry * self.gain * dt / max(s.span_x_deg, 1e-3)
        dv = -rp * self.gain * dt / max(s.span_y_deg, 1e-3)
        u, v = self.uv[0] + du, self.uv[1] + dv
        if target is not None and s.pull_deg > 0.0:
            w = smoothstep((self.speed - s.pull_start_dps) / max(s.pull_full_dps - s.pull_start_dps, 1e-3))
            frac = 1.0 - math.exp(-math.hypot(ry, rp) * dt * w / s.pull_deg)
            tu, tv = min(max(target[0], 0.0), 1.0), min(max(target[1], 0.0), 1.0)
            u += frac * (tu - u)
            v += frac * (tv - v)
        self.uv = (min(max(u, 0.0), 1.0), min(max(v, 0.0), 1.0))
        return self.uv
