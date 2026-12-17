"""One-Euro filter (Casiez, Roussel & Vogel, CHI 2012) and small helpers."""

from __future__ import annotations

import math


def _alpha(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff_hz, 1e-6))
    return 1.0 / (1.0 + tau / max(dt, 1e-6))


class OneEuroFilter:
    """Speed-adaptive low-pass: heavy smoothing when slow, low lag when fast."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x: float | None = None
        self._dx = 0.0
        self._t: float | None = None

    def reset(self, value: float | None = None, t: float | None = None) -> None:
        self._x = value
        self._dx = 0.0
        self._t = t

    @property
    def value(self) -> float | None:
        return self._x

    def __call__(self, x: float, t: float) -> float:
        if self._x is None or self._t is None:
            self._x, self._t, self._dx = x, t, 0.0
            return x
        dt = t - self._t
        if dt <= 0.0:
            dt = 1e-3
        self._t = t
        dx = (x - self._x) / dt
        a_d = _alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1.0 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        a = _alpha(cutoff, dt)
        self._x = a * x + (1.0 - a) * self._x
        return self._x


class OneEuro2D:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0) -> None:
        self.fx = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self.fy = OneEuroFilter(min_cutoff, beta, d_cutoff)

    def configure(self, min_cutoff: float, beta: float, d_cutoff: float) -> None:
        for f in (self.fx, self.fy):
            f.min_cutoff, f.beta, f.d_cutoff = min_cutoff, beta, d_cutoff

    def reset(self, xy: tuple[float, float] | None = None, t: float | None = None) -> None:
        self.fx.reset(None if xy is None else xy[0], t)
        self.fy.reset(None if xy is None else xy[1], t)

    def __call__(self, xy: tuple[float, float], t: float) -> tuple[float, float]:
        return self.fx(xy[0], t), self.fy(xy[1], t)


class RateMeter:
    """Exponentially-weighted event rate (Hz)."""

    def __init__(self, tau_s: float = 1.0) -> None:
        self.tau = tau_s
        self.hz = 0.0
        self._last: float | None = None

    def tick(self, t: float) -> float:
        if self._last is not None:
            dt = max(t - self._last, 1e-4)
            a = 1.0 - math.exp(-dt / self.tau)
            self.hz += a * (1.0 / dt - self.hz)
        self._last = t
        return self.hz


class Ema:
    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self.value: float | None = None

    def update(self, x: float) -> float:
        self.value = x if self.value is None else self.value + self.alpha * (x - self.value)
        return self.value
