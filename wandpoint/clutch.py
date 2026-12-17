"""Clutch state machine: decides when the wand is allowed to move the cursor.

States
------
AIMING             cursor follows the wand
PAUSED_HORIZONTAL  phone rotated toward landscape (hysteresis + debounce)
PAUSED_FLAT        phone lying flat and at rest (set down on the desk)
DISCONNECTED       no phone

Scrolling is an orthogonal "hold": while the thumb is on the scroll pad (or
momentum is running) the cursor is frozen but the state stays AIMING.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from wandpoint.config import ClutchConfig


class ClutchState(str, Enum):
    AIMING = "AIMING"
    PAUSED_HORIZONTAL = "PAUSED_HORIZONTAL"
    PAUSED_FLAT = "PAUSED_FLAT"
    DISCONNECTED = "DISCONNECTED"


@dataclass(slots=True)
class ClutchInput:
    t_s: float
    landscape_deg: float
    flat_tilt_deg: float
    gyro_dps: float  # |rotation rate|
    user_acc_ms2: float  # |acceleration without gravity|
    vision_horizontal_vote: float = 0.0  # -1 (confidently vertical) .. +1 (confidently horizontal)


@dataclass(slots=True)
class ClutchTransition:
    old: ClutchState
    new: ClutchState


class Clutch:
    def __init__(self, cfg: ClutchConfig) -> None:
        self.cfg = cfg
        self.state = ClutchState.DISCONNECTED
        self._landscape_since: float | None = None
        self._portrait_since: float | None = None
        self._still_since: float | None = None

    def connect(self) -> ClutchTransition | None:
        if self.state is ClutchState.DISCONNECTED:
            return self._set(ClutchState.AIMING)
        return None

    def disconnect(self) -> ClutchTransition | None:
        self._landscape_since = self._portrait_since = self._still_since = None
        if self.state is not ClutchState.DISCONNECTED:
            return self._set(ClutchState.DISCONNECTED)
        return None

    def engage_threshold(self, vote: float) -> float:
        vote = max(-1.0, min(1.0, vote))
        return self.cfg.landscape_engage_deg - vote * self.cfg.vision_vote_deg

    def update(self, x: ClutchInput) -> ClutchTransition | None:
        if self.state is ClutchState.DISCONNECTED:
            self._set(ClutchState.AIMING)
        cfg = self.cfg
        debounce = cfg.debounce_ms / 1000.0

        # --- landscape detection with hysteresis + debounce -------------------
        engage = self.engage_threshold(x.vision_horizontal_vote)
        if x.landscape_deg >= engage:
            self._landscape_since = self._landscape_since if self._landscape_since is not None else x.t_s
        else:
            self._landscape_since = None
        if x.landscape_deg <= cfg.landscape_release_deg:
            self._portrait_since = self._portrait_since if self._portrait_since is not None else x.t_s
        else:
            self._portrait_since = None

        # --- flat-at-rest detection --------------------------------------------
        is_flat = x.flat_tilt_deg <= cfg.flat_tilt_deg
        is_still = x.gyro_dps <= cfg.flat_still_gyro_dps and x.user_acc_ms2 <= cfg.flat_still_acc_ms2
        if cfg.flat_enabled and is_flat and is_still:
            self._still_since = self._still_since if self._still_since is not None else x.t_s
        else:
            self._still_since = None

        if self.state is ClutchState.AIMING:
            if self._landscape_since is not None and x.t_s - self._landscape_since >= debounce:
                return self._set(ClutchState.PAUSED_HORIZONTAL)
            if self._still_since is not None and x.t_s - self._still_since >= cfg.flat_still_ms / 1000.0:
                return self._set(ClutchState.PAUSED_FLAT)
        elif self.state is ClutchState.PAUSED_HORIZONTAL:
            if self._portrait_since is not None and x.t_s - self._portrait_since >= debounce:
                return self._set(ClutchState.AIMING)
        elif self.state is ClutchState.PAUSED_FLAT:
            if self._landscape_since is not None and x.t_s - self._landscape_since >= debounce:
                return self._set(ClutchState.PAUSED_HORIZONTAL)
            lifted = x.gyro_dps >= cfg.flat_release_gyro_dps or x.flat_tilt_deg > cfg.flat_tilt_deg + 8.0
            if lifted:
                self._still_since = None
                return self._set(ClutchState.AIMING)
        return None

    def _set(self, new: ClutchState) -> ClutchTransition:
        old, self.state = self.state, new
        return ClutchTransition(old, new)
