"""The WandPoint engine: telemetry -> clutch -> neural fusion -> One-Euro -> SendInput.

Runs inside the asyncio thread; every IMU packet is processed synchronously
(sub-millisecond) and immediately turned into a cursor update. The webcam runs
in its own thread and is only *read* here (latest result), so a 30 fps camera
never delays a 60-100 Hz IMU update.

All three pointer estimates (FUSED_NN, IMU_ONLY, WEBCAM_ONLY) are computed on
every frame so the HUD can plot them side by side; only the selected mode drives
the real cursor.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from wandpoint.clutch import Clutch, ClutchInput, ClutchState, ClutchTransition
from wandpoint.config import AppConfig, PointerMode, save_config
from wandpoint.desktop.monitors import Monitor, Rect, select_target, target_monitor
from wandpoint.desktop.win32_input import MouseButton, MouseController, double_click_time_s
from wandpoint.filters import Ema, OneEuro2D, RateMeter
from wandpoint.geometry import (
    GYRO_CONVENTIONS, GyroAxisCheck, canonical_rot, gyro_prior_from_user_agent, ray_from_orientation, ray_rates,
    rotation_matrix, tilt_features, wrap_deg,
)
from wandpoint.ml.calibrate import CalibrationProfile, CalibrationSample, CalibrationSession, fit_calibration
from wandpoint.ml.features import AnchorDelta, fusion_feature_vector, gravity_in_device, imu_feature_vector
from wandpoint.ml.inference import DEFAULT_STATE_PROBS, FusionRuntime, IntentOutput, IntentRuntime, load_fusion
from wandpoint.motion import MotionSettings, RelativePointer
from wandpoint.pointer import CamMapping, PointerChannel, RayMapping
from wandpoint.protocol import (
    Button, ButtonAction, ButtonPacket, ImuFlags, ImuPacket, PingPacket, ScrollPacket, ScrollPhase,
)
from wandpoint.recorder import SessionRecorder
from wandpoint.vision.types import VisionResult

log = logging.getLogger(__name__)

VISION_MAX_AGE_S = 0.25
HEURISTIC_GATE_S = 0.07
CAL_WINDOW = (0.30, 0.04)  # seconds before the tap that are averaged
DRIFT_SIGMA_REF = 0.02  # uv units: drift observation std at which confidence = 0.5
DRIFT_LIMIT_UV = 0.08  # the webcam drift observer may never move the cursor more than this
CAL_MAX_SPREAD_DEG = 1.2  # a calibration tap is rejected if the hand moved more than this
VISION_TRUST_LOO_UV = 0.15  # absolute style uses the webcam only if calibration showed it predicts this well
VISION_TRUST_POINTS = 6
AUTO_CHUNK_FRAMES = 60 * 300  # flush the everyday recording every ~5 minutes of phone time
AUTO_MIN_FRAMES = 600  # don't keep chunks shorter than ~10 s
# Double-click: Windows only pairs two clicks that land within a few pixels (SM_CXDOUBLECLK, 4 px),
# but tapping the phone nudges the cursor further than that on a 4K screen. A second left tap that
# comes quickly and lands near the first is snapped back onto it, and the cursor is held there
# while the finger is down (released early if the press turns into a double-click-drag).
DOUBLE_CLICK_RADIUS_FRAC = 0.02  # of the screen width: ~77 px on a 4K monitor
DOUBLE_CLICK_HOLD_S = 0.25
POINT_FULL_GAIN_DPS = 30.0  # point style: turn speed at which the cursor fully keeps pace with the phone


class VisionProvider(Protocol):
    def latest(self) -> VisionResult | None: ...
    def set_overlay(self, info: dict[str, Any]) -> None: ...
    def stats(self) -> dict[str, Any]: ...


class CalibrationOverlayLike(Protocol):
    def show(self, rect: Rect, targets: tuple[tuple[float, float], ...]) -> None: ...
    def set_index(self, index: int) -> None: ...
    def show_message(self, text: str, close_after_s: float) -> None: ...
    def close(self) -> None: ...


OverlayFactory = Callable[[Callable[[], None]], CalibrationOverlayLike]
Dispatcher = Callable[..., Any]


class LatencyStat:
    def __init__(self, n: int = 240) -> None:
        self.buf: deque[float] = deque(maxlen=n)

    def add(self, v: float) -> None:
        self.buf.append(v)

    def summary(self) -> dict[str, float]:
        if not self.buf:
            return {"mean": 0.0, "p95": 0.0, "max": 0.0}
        a = np.fromiter(self.buf, dtype=np.float64)
        return {"mean": float(a.mean()), "p95": float(np.percentile(a, 95)), "max": float(a.max())}


@dataclass
class ModeTrace:
    uv: tuple[float, float] = (0.5, 0.5)
    filt: OneEuro2D = field(default_factory=OneEuro2D)
    out: tuple[float, float] = (0.5, 0.5)
    rel: RelativePointer = field(default_factory=RelativePointer)


class Engine:
    def __init__(
        self,
        cfg: AppConfig,
        mouse: MouseController,
        monitors: list[Monitor],
        *,
        intent: IntentRuntime | None = None,
        fusion: FusionRuntime | None = None,
        vision: VisionProvider | None = None,
        profile: CalibrationProfile | None = None,
        overlay_factory: OverlayFactory | None = None,
        clock: Callable[[], float] = time.perf_counter,
        persist_settings: bool = True,
        auto_record_dir: Path | None = None,
        auto_record_cap_mb: float = 300.0,
    ) -> None:
        self.cfg = cfg
        self.mouse = mouse
        self.monitors = monitors
        self.intent = intent
        self.fusion = fusion
        self.vision = vision
        self.overlay_factory = overlay_factory
        self.clock = clock
        self.persist_settings = persist_settings
        self.dispatch: Dispatcher = lambda fn, *a: fn(*a)

        self.clutch = Clutch(cfg.clutch)
        self.mouse.set_enabled(cfg.pointer.output_enabled)
        self.rect = select_target(monitors, cfg.pointer.target_monitor)
        self.mapping = RayMapping(cfg.pointer.h_span_deg, cfg.pointer.v_span_deg)
        self.cam_mapping = CamMapping()
        self.profile: CalibrationProfile | None = None
        self.hand_ref: tuple[float, float, float] | None = None
        self.face_ref: tuple[float, float, float] | None = None
        self.channels = {"fused": PointerChannel("fused"), "imu": PointerChannel("imu"), "point": PointerChannel("point")}
        self.cam_offset = (0.0, 0.0)
        self.traces = {m: ModeTrace() for m in PointerMode}
        self._configure_filters()

        # sensor state
        self.connected = False
        self._last_t_ms: float | None = None
        self._prev_flags = ImuFlags.NONE
        self._yaw_raw_prev: float | None = None
        self.ori_ray = (0.0, 0.0)  # unwrapped yaw, pitch (deg)
        self.fused_ray = (0.0, 0.0)
        self.imu_ray = (0.0, 0.0)
        self._ori_prev: tuple[float, float] | None = None
        self._first_frame = True
        self._r = np.eye(3)
        self.gyro_axes = GyroAxisCheck()
        self._pending_onset = {MouseButton.LEFT: False, MouseButton.RIGHT: False}
        self._last_tap_s = -1e9
        self._last_flick_s = -1e9
        self.intent_out: IntentOutput | None = None
        self.gate = 0.0
        self.drift = (0.0, 0.0)
        self.parallax = (0.0, 0.0)
        self.tilt_landscape = 0.0
        self.tilt_flat = 90.0
        self.scroll_hold = False
        self.drag_locked = False
        self._last_vision_t = -1.0
        self._last_vision: VisionResult | None = None

        # stats
        self.imu_rate = RateMeter()
        self.proc_ms = LatencyStat()
        self.infer_ms = LatencyStat()
        self.fusion_ms = LatencyStat()
        self.rtt_ms = Ema(0.3)
        self.sensor_interval_ms = Ema(0.05)
        self.packets = 0
        self.clicks = 0
        self.double_clicks = 0
        self.double_click_s = double_click_time_s()
        self._last_left_click: tuple[float, int, int] | None = None  # (time, x, y) of the last left press
        self._click_pin: tuple[int, int] | None = None  # cursor held here during a double-click press
        self._click_pin_until = 0.0

        # calibration / recording
        self.history: deque[tuple[float, float, float, tuple[float, float, float, float] | None,
                                  tuple[float, float, float, float] | None]] = deque(maxlen=200)
        self.calibration: CalibrationSession | None = None
        self.last_calibration: CalibrationSession | None = None
        self._overlay: CalibrationOverlayLike | None = None
        self.recorder = SessionRecorder()
        self.auto_record_dir = auto_record_dir
        self.auto_recorder = SessionRecorder(cap_mb=auto_record_cap_mb) if auto_record_dir is not None else None
        self.on_auto_chunk: Callable[[Path], None] | None = None
        self.personal: Any = None  # PersonalTrainer (duck-typed: status/trigger/revert)
        self._point_yaw_stale = False
        self._simulated_phone = False
        self._lock = threading.RLock()
        if profile is not None:
            self.apply_profile(profile, anchor_now=False)

    # ------------------------------------------------------------ plumbing
    def set_dispatcher(self, dispatch: Dispatcher) -> None:
        """Thread-safe scheduler into the engine thread (e.g. loop.call_soon_threadsafe)."""
        self.dispatch = dispatch

    def _configure_filters(self) -> None:
        p = self.cfg.pointer
        ms = self.motion_settings()
        for tr in self.traces.values():
            tr.filt.configure(p.one_euro_min_cutoff, p.one_euro_beta, p.one_euro_d_cutoff)
            tr.rel.configure(ms)

    def motion_settings(self) -> MotionSettings:
        """Relative/point-style gains. Calibration (if any) sets the natural span.

        In point style the full-speed gain is exactly 1 and sensitivity is ignored: the cursor has to
        move as far as the pointing direction does, or the pull would keep fighting the gain."""
        p = self.cfg.pointer
        sx, sy = p.h_span_deg, p.v_span_deg
        if self.profile is not None:
            sx = float(self.profile.report.get("h_span_deg", sx)) or sx
            sy = float(self.profile.report.get("v_span_deg", sy)) or sy
        if p.style == "point":
            return MotionSettings(
                span_x_deg=sx, span_y_deg=sy, still_threshold_dps=p.still_threshold_dps,
                precision_gain=min(p.precision_gain, 1.0), fast_gain=1.0, fast_speed_dps=POINT_FULL_GAIN_DPS,
                pull_deg=max(p.point_pull_deg, 0.1),
            )
        k = max(p.sensitivity, 0.05)
        return MotionSettings(
            span_x_deg=sx / k, span_y_deg=sy / k, still_threshold_dps=p.still_threshold_dps,
            precision_gain=p.precision_gain, fast_gain=p.fast_gain,
        )

    @property
    def relative(self) -> bool:
        """Point and relative styles both drive the cursor through RelativePointer."""
        return self.cfg.pointer.style != "absolute"

    def pointing_uv(self) -> tuple[float, float] | None:
        """Where the phone actually points (point style only). Unlike the other channels this one is
        never re-anchored to the cursor, which is what keeps cursor and phone in step."""
        if self.cfg.pointer.style != "point":
            return None
        ch = self.channels["point"]
        if ch.ref is None:
            ch.anchor(self.mapping, *self.fused_ray, self.traces[PointerMode.FUSED_NN].out)
            self._point_yaw_stale = False
        elif self._point_yaw_stale:
            ch.anchor_yaw(self.mapping, *self.fused_ray, self.traces[PointerMode.FUSED_NN].out[0])
            self._point_yaw_stale = False
        return ch.uv(self.mapping, *self.fused_ray)

    def vision_trusted(self) -> bool:
        """Absolute-style fusion only listens to the webcam if calibration proved it predicts the cursor."""
        if self.profile is None:
            return False
        r = self.profile.report
        return r.get("cam_points", 0.0) >= VISION_TRUST_POINTS and r.get("cam_loo_err_uv", 1.0) <= VISION_TRUST_LOO_UV

    def vision_active(self) -> bool:
        """A camera is running and the webcam is switched on (it is off by default)."""
        return self.vision is not None and self.cfg.vision.enabled

    def _vision_latest(self, now: float) -> VisionResult | None:
        if self.vision is None or not self.cfg.vision.enabled:
            return None
        res = self.vision.latest()
        if res is None or now - res.t_capture > VISION_MAX_AGE_S:
            return None
        return res

    def apply_profile(self, profile: CalibrationProfile, anchor_now: bool = True) -> None:
        self.profile = profile
        self.mapping = profile.ray_mapping
        self.cam_mapping = profile.cam_mapping
        self.hand_ref = profile.hand_ref
        self.face_ref = profile.face_ref
        if profile.fusion_checkpoint and self.fusion is not None:
            try:
                from pathlib import Path

                self.fusion.replace_model(load_fusion(Path(profile.fusion_checkpoint)))
            except (OSError, RuntimeError, KeyError) as exc:
                log.warning("adapted fusion model unavailable (%s); using baseline", exc)
        self.drift = (0.0, 0.0)
        self._configure_filters()
        if anchor_now:
            for ch in self.channels.values():
                ch.ref = profile.ref_ray
                ch.offset = (0.0, 0.0)
            # Fused/IMU rays are re-based onto the attitude ray used during calibration.
            self.fused_ray = self.ori_ray
            self.imu_ray = self.ori_ray
            self.cam_offset = (0.0, 0.0)
        else:
            self._first_frame = True
        # A profile fitted just now matches this connection's heading; one loaded from disk does not.
        self._point_yaw_stale = not anchor_now

    # ----------------------------------------------------------- connection
    def on_phone_connected(self, info: dict[str, Any]) -> None:
        with self._lock:
            self.connected = True
            self._simulated_phone = False
            self._last_t_ms = None
            self._yaw_raw_prev = None
            self._ori_prev = None
            self._first_frame = True
            self._point_yaw_stale = True  # new page load = new iOS heading reference
            if self.intent:
                self.intent.reset()
            self.clutch.connect()

    def on_phone_hello(self, info: dict[str, Any]) -> None:
        with self._lock:
            ua = str(info.get("ua", ""))
            if not self.gyro_axes.decided or self.gyro_axes.convention != gyro_prior_from_user_agent(ua):
                self.gyro_axes.reset(gyro_prior_from_user_agent(ua))
            # The simulated phone must never end up in the user's personal training data.
            if ua.startswith("wandpoint-sim"):
                self._simulated_phone = True
                if self.auto_recorder is not None and self.auto_recorder.active:
                    self.auto_recorder.discard()
                log.info("simulated phone: everyday recording paused for this connection")

    def on_phone_disconnected(self) -> None:
        with self._lock:
            self.connected = False
            self._flush_auto(restart=False)
            self.clutch.disconnect()
            self.mouse.release_all()
            self.drag_locked = False
            self.scroll_hold = False
            self._click_pin = None
            self._last_left_click = None
            if self.calibration is not None:
                self.cancel_calibration("phone disconnected")

    # -------------------------------------------------------------- packets
    def handle_packet(self, pkt: Any) -> None:
        with self._lock:
            if isinstance(pkt, ImuPacket):
                self._on_imu(pkt)
            elif isinstance(pkt, ButtonPacket):
                self._on_button(pkt)
            elif isinstance(pkt, ScrollPacket):
                self._on_scroll(pkt)
            elif isinstance(pkt, PingPacket):
                if pkt.last_rtt_ms > 0:
                    self.rtt_ms.update(pkt.last_rtt_ms)

    def _on_imu(self, p: ImuPacket) -> None:
        now = p.recv_s or self.clock()
        self.packets += 1
        self.imu_rate.tick(now)
        dt = (p.t_ms - self._last_t_ms) / 1000.0 if self._last_t_ms is not None else (p.interval_ms or 16.7) / 1000.0
        dt = min(max(dt, 0.002), 0.1)
        self._last_t_ms = p.t_ms
        if p.interval_ms > 0:
            self.sensor_interval_ms.update(p.interval_ms)

        # --- attitude -> wand ray ------------------------------------------
        ori_valid = bool(p.flags & ImuFlags.ORIENTATION_VALID)
        if ori_valid:
            self._r = rotation_matrix(*p.ori)
            yaw_raw, pitch = ray_from_orientation(p.ori[0], p.ori[1])
            if self._yaw_raw_prev is None:
                yaw_u = yaw_raw
            else:
                yaw_u = self.ori_ray[0] + wrap_deg(yaw_raw - self._yaw_raw_prev)
            self._yaw_raw_prev = yaw_raw
            self.ori_ray = (yaw_u, pitch)
        if self._ori_prev is not None and ori_valid:
            ori_rates = ((self.ori_ray[0] - self._ori_prev[0]) / dt, (self.ori_ray[1] - self._ori_prev[1]) / dt)
            if self.gyro_axes.update(self._r, p.rot, ori_rates):
                log.info("gyro axis order: %s (agreement with orientation %s)", self.gyro_axes.convention,
                         {k: round(v, 2) for k, v in self.gyro_axes.scores.items()})
        self._ori_prev = self.ori_ray if ori_valid else self._ori_prev
        rot = canonical_rot(p.rot, self.gyro_axes.convention)
        yaw_rate, pitch_rate, roll_rate = ray_rates(self._r, rot)

        tilt = tilt_features(p.ori if ori_valid else None, p.acc_g)
        self.tilt_landscape, self.tilt_flat = tilt.landscape_deg, tilt.flat_tilt_deg
        gyro_mag = math.sqrt(sum(v * v for v in p.rot))
        acc_mag = math.sqrt(sum(v * v for v in p.acc))

        left_on = bool(p.flags & ImuFlags.LEFT_DOWN) and not (self._prev_flags & ImuFlags.LEFT_DOWN)
        right_on = bool(p.flags & ImuFlags.RIGHT_DOWN) and not (self._prev_flags & ImuFlags.RIGHT_DOWN)
        left_on = left_on or self._pending_onset[MouseButton.LEFT]
        right_on = right_on or self._pending_onset[MouseButton.RIGHT]
        self._pending_onset = {MouseButton.LEFT: False, MouseButton.RIGHT: False}
        self._prev_flags = p.flags

        # --- neural intent / recoil -----------------------------------------
        feat = imu_feature_vector(
            yaw_rate, pitch_rate, roll_rate, p.acc, gravity_in_device(self._r), tilt.landscape_deg,
            left_on, right_on, dt,
        )
        if self.intent is not None:
            self.intent_out = self.intent.step(feat)
            self.infer_ms.add(self.intent_out.infer_ms)
            nn_gate = self.intent_out.gate
        else:
            self.intent_out = None
            since = now - self._last_tap_s
            # Hold fully for ~70 ms, then fade out over 50 ms (no hard edge at 60 Hz sampling).
            nn_gate = 1.0 if since < HEURISTIC_GATE_S else max(0.0, 1.0 - (since - HEURISTIC_GATE_S) / 0.05)
        self.gate = nn_gate

        # --- clutch ------------------------------------------------------------
        vision = self._vision_latest(now)
        vote = vision.horizontal_vote if vision is not None else 0.0
        trans = self.clutch.update(ClutchInput(now, tilt.landscape_deg, tilt.flat_tilt_deg, gyro_mag, acc_mag, vote))
        if trans is not None:
            self._on_transition(trans)

        # --- ray integration ---------------------------------------------------
        if self._first_frame:
            self.fused_ray = self.ori_ray
            self.imu_ray = self.ori_ray
        self.imu_ray = (self.imu_ray[0] + yaw_rate * dt, self.imu_ray[1] + pitch_rate * dt)
        if self.intent_out is not None:
            om = (self.intent_out.yaw_rate, self.intent_out.pitch_rate)
        else:
            om = (yaw_rate, pitch_rate)
        damp = 1.0 - self.cfg.pointer.recoil_damping * self.gate
        fy = self.fused_ray[0] + om[0] * damp * dt
        fp = self.fused_ray[1] + om[1] * damp * dt
        if ori_valid:
            k = min(1.0, dt / max(self.cfg.pointer.orientation_pull_tau_s, 1e-3)) * (1.0 - self.gate)
            fy += k * (self.ori_ray[0] - fy)
            fp += k * (self.ori_ray[1] - fp)
        self.fused_ray = (fy, fp)
        raw_rates = (yaw_rate, pitch_rate)
        clean_rates = (om[0] * damp, om[1] * damp)

        if (
            self.cfg.pointer.recenter_flick_enabled and self.intent_out is not None
            and self.intent_out.state_probs[2] >= self.cfg.pointer.recenter_flick_threshold
            and now - self._last_flick_s > 1.0 and self.clutch.state is ClutchState.AIMING
        ):
            self._last_flick_s = now
            self.recenter()

        # --- per-mode pointer estimates ---------------------------------------
        if self._first_frame:
            self._first_frame = False
            self._anchor_all(self._current_cursor_uv(), vision)
        self._update_traces(now, dt, vision, raw_rates, clean_rates)

        if self.calibration is not None:
            self.history.append((now, self.ori_ray[0], self.ori_ray[1], *self._anchor_tuples(vision)))

        if self._click_pin is not None and now >= self._click_pin_until:
            self._release_click_pin()  # held long enough: it's a double-click-drag, let it move
        if self._may_move():
            self._emit(self.traces[self.cfg.pointer.mode].out)

        self.proc_ms.add((self.clock() - now) * 1000.0)
        if self.recorder.active or self.auto_recorder is not None:
            self._record(p, now, feat, vision, raw_rates, clean_rates)

    def _anchor_tuples(self, vision: VisionResult | None):
        if vision is None:
            return None, None
        h = vision.hand
        f = vision.face
        return (
            None if h is None else (h.x, h.y, h.s, h.conf),
            None if f is None else (f.x, f.y, f.s, f.conf),
        )

    def _deltas(self, vision: VisionResult | None) -> tuple[AnchorDelta, AnchorDelta]:
        hd, fd = AnchorDelta(), AnchorDelta()
        if not self.vision_trusted():
            return hd, fd
        if vision is not None and vision.hand is not None and self.hand_ref is not None:
            h = vision.hand
            hd = AnchorDelta(h.x - self.hand_ref[0], h.y - self.hand_ref[1], h.s - self.hand_ref[2], h.conf)
        if vision is not None and vision.face is not None and self.face_ref is not None:
            f = vision.face
            fd = AnchorDelta(f.x - self.face_ref[0], f.y - self.face_ref[1], f.s - self.face_ref[2], f.conf)
        return hd, fd

    def _update_traces(
        self, now: float, dt: float, vision: VisionResult | None,
        raw_rates: tuple[float, float] = (0.0, 0.0), clean_rates: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        if self.relative:
            fused = self.traces[PointerMode.FUSED_NN]
            target = self.pointing_uv() if self.clutch.state is ClutchState.AIMING else None
            fused.uv = fused.out = fused.rel.step(clean_rates[0], clean_rates[1], dt, target)
            imu = self.traces[PointerMode.IMU_ONLY]
            imu.uv = imu.out = imu.rel.step(raw_rates[0], raw_rates[1], dt)
            cam = self.traces[PointerMode.WEBCAM_ONLY]
            cam_uv = self._cam_uv(vision)
            if cam_uv is not None:
                cam.uv = cam_uv
            cam.out = cam.filt(cam.uv, now)
            self.parallax = (0.0, 0.0)
            return
        fused_ch = self.channels["fused"]
        dyaw, dpitch = fused_ch.rel(*self.fused_ray)
        base = self.mapping(dyaw, dpitch)
        u_imu = (base[0] + fused_ch.offset[0], base[1] + fused_ch.offset[1])

        self.parallax = (0.0, 0.0)
        if self.fusion is not None and self.profile is not None and self.clutch.state is ClutchState.AIMING:
            hd, fd = self._deltas(vision)
            out = self.fusion.step(fusion_feature_vector(base[0], base[1], dyaw, dpitch, hd, fd))
            self.fusion_ms.add(out.infer_ms)
            self.parallax = out.parallax
            if hd.conf > 0.0:
                a = min(1.0, dt / max(self.cfg.pointer.drift_tau_s, 1e-3))
                d = list(self.drift)
                for i in range(2):
                    conf = hd.conf / (1.0 + math.exp(out.drift_logvar[i]) / DRIFT_SIGMA_REF**2)
                    d[i] += a * conf * (out.drift[i] - d[i])
                    d[i] = min(max(d[i], -DRIFT_LIMIT_UV), DRIFT_LIMIT_UV)
                self.drift = (d[0], d[1])
        fused_uv = (u_imu[0] + self.parallax[0] + self.drift[0], u_imu[1] + self.parallax[1] + self.drift[1])
        self.traces[PointerMode.FUSED_NN].uv = fused_uv
        self.traces[PointerMode.IMU_ONLY].uv = self.channels["imu"].uv(self.mapping, *self.imu_ray)
        cam_uv = self._cam_uv(vision)
        if cam_uv is not None:
            self.traces[PointerMode.WEBCAM_ONLY].uv = cam_uv
        for tr in self.traces.values():
            tr.out = tr.filt(tr.uv, now)

    def _cam_uv(self, vision: VisionResult | None) -> tuple[float, float] | None:
        if vision is None or vision.hand is None or vision.hand.conf < 0.2:
            return None
        if self.hand_ref is None:
            self.hand_ref = (vision.hand.x, vision.hand.y, vision.hand.s)
        h = vision.hand
        u, v = self.cam_mapping(h.x - self.hand_ref[0], h.y - self.hand_ref[1], h.s - self.hand_ref[2])
        return u + self.cam_offset[0], v + self.cam_offset[1]

    def on_vision_frame(self) -> None:
        """Called (via dispatcher) when the camera publishes a frame; drives WEBCAM_ONLY without an IMU tick."""
        with self._lock:
            now = self.clock()
            vision = self._vision_latest(now)
            if vision is None or vision.t_capture == self._last_vision_t:
                return
            self._last_vision_t = vision.t_capture
            self._last_vision = vision
            if self.vision is not None:
                self.vision.set_overlay(self._overlay_info())

    def _overlay_info(self) -> dict[str, Any]:
        return {
            "mode": self.cfg.pointer.mode.value,
            "state": self.clutch.state.value,
            "dyaw": self.channels["fused"]._last_rel[0],
            "dpitch": self.channels["fused"]._last_rel[1],
            "uv": self.traces[self.cfg.pointer.mode].out,
            "gate": self.gate,
        }

    # ----------------------------------------------------------- transitions
    def _on_transition(self, tr: ClutchTransition) -> None:
        log.info("clutch %s -> %s", tr.old.value, tr.new.value)
        if tr.new is ClutchState.AIMING:
            self._anchor_all(self._current_cursor_uv(), self._vision_latest(self.clock()))
        elif tr.new is ClutchState.PAUSED_HORIZONTAL:
            # Typing mode: never leave a button held.
            self.mouse.release_all()
            self.drag_locked = False

    def _current_cursor_uv(self) -> tuple[float, float]:
        x, y = self.mouse.cursor_pos()
        r = self.rect
        u = (x - r.left) / max(r.width - 1, 1)
        v = (y - r.top) / max(r.height - 1, 1)
        return min(max(u, 0.0), 1.0), min(max(v, 0.0), 1.0)

    def _anchor_all(self, cursor_uv: tuple[float, float], vision: VisionResult | None) -> None:
        """Re-engage without a jump: solve offsets so every mode currently maps to the cursor."""
        corr = (self.parallax[0] + self.drift[0], self.parallax[1] + self.drift[1])
        self.channels["fused"].anchor(self.mapping, *self.fused_ray, (cursor_uv[0] - corr[0], cursor_uv[1] - corr[1]))
        self.channels["imu"].anchor(self.mapping, *self.imu_ray, cursor_uv)
        self.cam_offset = (0.0, 0.0)
        cam = self._cam_uv(vision)
        if cam is not None:
            self.cam_offset = (cursor_uv[0] - cam[0], cursor_uv[1] - cam[1])
        now = self.clock()
        for tr in self.traces.values():
            tr.uv = cursor_uv
            tr.out = cursor_uv
            tr.filt.reset(cursor_uv, now)
            tr.rel.reset(cursor_uv)

    def recenter(self) -> None:
        with self._lock:
            center = (0.5, 0.5)
            for name, ray in (("fused", self.fused_ray), ("imu", self.imu_ray), ("point", self.fused_ray)):
                self.channels[name].recenter(self.mapping, *ray, center)
            self._point_yaw_stale = False
            self.drift = (0.0, 0.0)
            vision = self._vision_latest(self.clock())
            if self.profile is None and vision is not None and vision.hand is not None and vision.hand.conf > 0.3:
                self.hand_ref = (vision.hand.x, vision.hand.y, vision.hand.s)
                if vision.face is not None:
                    self.face_ref = (vision.face.x, vision.face.y, vision.face.s)
            self.cam_offset = (0.0, 0.0)
            cam = self._cam_uv(vision)
            if cam is not None:
                self.cam_offset = (center[0] - cam[0], center[1] - cam[1])
            now = self.clock()
            for tr in self.traces.values():
                tr.uv = tr.out = center
                tr.filt.reset(center, now)
                tr.rel.reset(center)
            if self._may_move():
                self._emit(center)
            log.info("recentered")

    # --------------------------------------------------------------- output
    def _may_move(self) -> bool:
        return (
            self.connected
            and self.cfg.pointer.output_enabled
            and self.clutch.state is ClutchState.AIMING
            and not (self.scroll_hold and self.cfg.clutch.scroll_freezes_cursor)
            and self.calibration is None
            and self._click_pin is None
        )

    def _release_click_pin(self) -> None:
        """Let the cursor move again after a double-click, continuing from where it was held."""
        if self._click_pin is None:
            return
        self._click_pin = None
        if self.connected and self.clutch.state is ClutchState.AIMING:
            self._anchor_all(self._current_cursor_uv(), self._vision_latest(self.clock()))

    def _emit(self, uv: tuple[float, float]) -> None:
        r = self.rect
        u = min(max(uv[0], 0.0), 1.0)
        v = min(max(uv[1], 0.0), 1.0)
        self.mouse.move_to(r.left + u * (r.width - 1), r.top + v * (r.height - 1))

    def _clicks_allowed(self) -> bool:
        return self.connected and self.clutch.state in (ClutchState.AIMING, ClutchState.PAUSED_FLAT)

    def _on_button(self, b: ButtonPacket) -> None:
        now = b.recv_s or self.clock()
        self.recorder.event(now, "button", float(b.button), float(b.action))
        if self.auto_recorder is not None and not self._simulated_phone:
            self.auto_recorder.event(now, "button", float(b.button), float(b.action))
        if b.button in (Button.LEFT, Button.RIGHT) and b.action is ButtonAction.DOWN:
            self._last_tap_s = now
            self._pending_onset[MouseButton.LEFT if b.button is Button.LEFT else MouseButton.RIGHT] = True
        if self.calibration is not None:
            if b.button is Button.LEFT and b.action is ButtonAction.DOWN:
                self._calibration_tap(now)
            return
        if b.button is Button.RECENTER:
            self.recenter()
            return
        if b.button is Button.DRAG_LOCK:
            if b.action is ButtonAction.TOGGLE_ON and self._clicks_allowed():
                self.mouse.press(MouseButton.LEFT)
                self.drag_locked = True
            elif b.action is ButtonAction.TOGGLE_OFF:
                self.mouse.release(MouseButton.LEFT)
                self.drag_locked = False
            return
        btn = MouseButton.LEFT if b.button is Button.LEFT else MouseButton.RIGHT
        if b.action is ButtonAction.DOWN:
            if self._clicks_allowed():
                if btn is MouseButton.LEFT:
                    self._snap_double_click(now)
                self.mouse.press(btn)
                self.clicks += 1
        elif b.action is ButtonAction.UP:
            if not (btn is MouseButton.LEFT and self.drag_locked):
                self.mouse.release(btn)
            if btn is MouseButton.LEFT:
                self._release_click_pin()

    def _snap_double_click(self, now: float) -> None:
        """Second quick left tap near the first: put it exactly on the first so Windows pairs them."""
        x, y = self.mouse.cursor_pos()
        last = self._last_left_click
        self._last_left_click = (now, x, y)
        if last is None or now - last[0] > self.double_click_s:
            return
        if math.hypot(x - last[1], y - last[2]) > DOUBLE_CLICK_RADIUS_FRAC * self.rect.width:
            return  # a deliberate click somewhere else
        self.mouse.move_to(last[1], last[2])
        self._click_pin = (last[1], last[2])
        self._click_pin_until = now + DOUBLE_CLICK_HOLD_S
        self._last_left_click = None  # a third tap starts a fresh pair (Windows sees triple-clicks itself)
        self.double_clicks += 1

    def _on_scroll(self, s: ScrollPacket) -> None:
        now = s.recv_s or self.clock()
        self.recorder.event(now, "scroll", float(s.phase), s.dx, s.dy)
        if self.auto_recorder is not None and not self._simulated_phone:
            self.auto_recorder.event(now, "scroll", float(s.phase), s.dx, s.dy)
        if s.phase is ScrollPhase.BEGIN:
            self.scroll_hold = True
        elif s.phase in (ScrollPhase.MOMENTUM_END, ScrollPhase.CANCEL):
            if self.scroll_hold:
                self.scroll_hold = False
                if self.clutch.state is ClutchState.AIMING:
                    self._anchor_all(self._current_cursor_uv(), self._vision_latest(now))
        elif s.phase in (ScrollPhase.MOVE, ScrollPhase.MOMENTUM):
            if not self.connected or self.clutch.state is ClutchState.DISCONNECTED or self.calibration is not None:
                return
            sc = self.cfg.scroll
            sign = 1.0 if sc.natural else -1.0
            # Natural: finger up (dy < 0) moves content up = scroll down = negative wheel.
            self.mouse.scroll(sign * s.dy * sc.wheel_units_per_px, -sign * s.dx * sc.hwheel_units_per_px)

    # ----------------------------------------------------------- calibration
    def start_calibration(self) -> dict[str, Any]:
        with self._lock:
            if not self.connected:
                return {"ok": False, "error": "connect the phone first"}
            if self.calibration is not None:
                return {"ok": False, "error": "calibration already running"}
            self.mouse.release_all()
            self.drag_locked = False
            self.calibration = CalibrationSession()
            self.history.clear()
            if self.overlay_factory is not None:
                self._overlay = self.overlay_factory(lambda: self.dispatch(self.cancel_calibration, "cancelled"))
                self._overlay.show(self.rect, self.calibration.targets)
            log.info("calibration started")
            return {"ok": True}

    def cancel_calibration(self, reason: str = "cancelled") -> None:
        with self._lock:
            if self.calibration is None:
                return
            self.calibration.cancelled = True
            self.calibration = None
            if self._overlay is not None:
                self._overlay.close()
                self._overlay = None
            if self.clutch.state is ClutchState.AIMING:
                self._anchor_all(self._current_cursor_uv(), self._vision_latest(self.clock()))
            log.info("calibration %s", reason)

    def _calibration_tap(self, now: float) -> None:
        sess = self.calibration
        assert sess is not None
        target = sess.current_target
        if target is None:
            return
        lo, hi = now - CAL_WINDOW[0], now - CAL_WINDOW[1]
        rows = [h for h in self.history if lo <= h[0] <= hi] or list(self.history)[-5:]
        if not rows:
            return
        yaws = np.array([r[1] for r in rows])
        pitches = np.array([r[2] for r in rows])
        spread = float(np.hypot(yaws.std(), pitches.std()))
        if spread > CAL_MAX_SPREAD_DEG:
            sess.hint = (f"Point {sess.index + 1}: your hand was still moving ({spread:.1f} deg). "
                         "Hold the phone steady on the target, then tap.")
            log.info("calibration tap rejected: spread %.2f deg", spread)
            if self._overlay is not None:
                self._overlay.set_index(sess.index)
            return
        sess.hint = None
        hands = [r[3] for r in rows if r[3] is not None]
        faces = [r[4] for r in rows if r[4] is not None]
        sample = CalibrationSample(
            target_u=target[0], target_v=target[1],
            yaw=float(np.median(yaws)), pitch=float(np.median(pitches)),
            hand=tuple(np.mean(hands, axis=0)) if hands else None,  # type: ignore[arg-type]
            face=tuple(np.mean(faces, axis=0)) if faces else None,  # type: ignore[arg-type]
            n_frames=len(rows), spread_deg=spread,
        )
        sess.add(sample)
        log.info("calibration point %d/%d: yaw %.2f pitch %.2f (spread %.2f deg)",
                 sess.index, len(sess.targets), sample.yaw, sample.pitch, sample.spread_deg)
        if self._overlay is not None:
            self._overlay.set_index(sess.index)
        if sess.done:
            self._finish_calibration(sess)

    def _finish_calibration(self, sess: CalibrationSession) -> None:
        mon = target_monitor(self.monitors, self.cfg.pointer.target_monitor)
        w_mm = float(mon.width_mm) if mon else 600.0
        h_mm = float(mon.height_mm) if mon else 340.0
        name = mon.device if mon else "unknown"
        base = self.fusion.model if self.fusion is not None else None
        if self._overlay is not None:
            self._overlay.show_message("Fitting your calibration...", 0.0)

        def work() -> None:
            try:
                profile = fit_calibration(sess.samples, name, w_mm, h_mm, base)
                profile.save()
                self.dispatch(self._calibration_done, sess, profile, None)
            except (ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
                self.dispatch(self._calibration_done, sess, None, str(exc))

        threading.Thread(target=work, name="calibration-fit", daemon=True).start()

    def _calibration_done(self, sess: CalibrationSession, profile: CalibrationProfile | None, error: str | None) -> None:
        with self._lock:
            if sess.cancelled:
                return
            sess.result, sess.error = profile, error
            self.last_calibration = sess
            self.calibration = None
            if profile is not None:
                self.apply_profile(profile, anchor_now=True)
                # Grade in degrees of aim: eyeballing a phone edge at a target is good to about 2-4 deg,
                # and steadiness was already enforced per tap, so "slower" is not the useful advice here.
                rep = profile.report
                err_deg = rep.get("ray_loo_err_uv", 0.0) * rep.get("h_span_deg", self.cfg.pointer.h_span_deg)
                if err_deg <= 3.5:
                    grade = "good"
                elif err_deg <= 6.0:
                    grade = "OK"
                else:
                    grade = "rough - try again, holding the phone the way you normally do"
                msg = f"Calibrated ({grade}): aim matches the screen to about {err_deg:.1f} deg"
                if self.vision_trusted() and self.cfg.pointer.style == "absolute":
                    msg += ", webcam helping"  # only worth saying when it is on; it is optional
            else:
                msg = f"Calibration failed: {error}"
            if self._overlay is not None:
                self._overlay.show_message(msg, 1.6)
                self._overlay = None
            log.info(msg)

    # ----------------------------------------------------------- recording
    def _record(
        self, p: ImuPacket, now: float, feat: np.ndarray, vision: VisionResult | None,
        raw_rates: tuple[float, float], clean_rates: tuple[float, float],
    ) -> None:
        """One telemetry row. Camera images are never stored - only the tracked anchor numbers."""
        io = self.intent_out
        nan4 = (math.nan,) * 4
        hand, face = self._anchor_tuples(vision)
        row = dict(
            t=now, t_ms=p.t_ms, flags=int(p.flags),
            acc=p.acc, acc_g=p.acc_g, rot=canonical_rot(p.rot, self.gyro_axes.convention),
            gyro_conv=float(GYRO_CONVENTIONS.index(self.gyro_axes.convention)),
            interval_ms=p.interval_ms, ori=p.ori,
            feat=feat, raw_rates=raw_rates, clean_rates=clean_rates,
            state=list(ClutchState).index(self.clutch.state),
            mode=list(PointerMode).index(self.cfg.pointer.mode), relative=1.0 if self.relative else 0.0,
            moving=1.0 if self._may_move() else 0.0,
            ori_ray=self.ori_ray, fused_ray=self.fused_ray, imu_ray=self.imu_ray,
            uv_fused=self.traces[PointerMode.FUSED_NN].out, uv_imu=self.traces[PointerMode.IMU_ONLY].out,
            uv_cam=self.traces[PointerMode.WEBCAM_ONLY].out, gate=self.gate,
            omega_hat=(io.yaw_rate, io.pitch_rate) if io else (math.nan, math.nan),
            hand=hand or nan4, face=face or nan4,
        )
        if self.recorder.active:
            self.recorder.frame(**row)
        auto = self.auto_recorder
        if auto is not None and not self._simulated_phone:
            if not auto.active and self.auto_record_dir is not None:
                auto.start(self.auto_record_dir, prefix="auto")
            auto.frame(**row)
            if auto.n_frames >= AUTO_CHUNK_FRAMES:
                self._flush_auto(restart=True)

    def _flush_auto(self, restart: bool) -> None:
        auto = self.auto_recorder
        if auto is None or not auto.active:
            return
        if auto.n_frames < AUTO_MIN_FRAMES:
            auto.discard()
        else:
            auto.stop(background=True, on_saved=self.on_auto_chunk)
        if restart and self.auto_record_dir is not None:
            auto.start(self.auto_record_dir, prefix="auto")

    def replace_intent(self, runtime: IntentRuntime) -> None:
        """Hot-swap the intent model (e.g. after personal fine-tuning) without dropping a frame."""
        with self._lock:
            runtime.reset()
            self.intent = runtime
            log.info("intent model swapped (%s)", runtime.source)

    def apply_auto_still_threshold(self, value: float) -> None:
        with self._lock:
            if not self.cfg.pointer.auto_still_threshold:
                return
            self.cfg.pointer.still_threshold_dps = round(float(value), 2)
            self._configure_filters()
            self._persist()
            log.info("still threshold tuned to %.2f deg/s from your clicks", value)

    # ------------------------------------------------------- status / HUD
    def fusion_status(self) -> str:
        mode = self.cfg.pointer.mode
        vision = self._vision_latest(self.clock())
        cam = f"cam {vision.hand.conf:.2f}" if vision is not None and vision.hand is not None else "no cam"
        if mode is PointerMode.IMU_ONLY:
            return "IMU only (raw gyro)"
        if mode is PointerMode.WEBCAM_ONLY:
            return f"webcam only · {cam}"
        nn = "NN" if self.intent is not None else "heuristic"
        cal = "calibrated" if self.profile is not None else "uncalibrated"
        return f"{nn} · {cal} · {cam}"

    def phone_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": self.clutch.state.value,
                "mode": self.cfg.pointer.mode.value,
                "frozen": self.scroll_hold,
                "fusion": self.fusion_status(),
                "calibrating": self.calibration is not None,
                "drag_locked": self.drag_locked,
                "output": self.cfg.pointer.output_enabled,
            }

    def hud_snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = self.clock()
            vision = self._vision_latest(now)
            vstats = self.vision.stats() if self.vision is not None else {}
            rtt = self.rtt_ms.value or 0.0
            proc = self.proc_ms.summary()
            sensor_half = (self.sensor_interval_ms.value or 16.7) / 2.0
            vision_ms = float(vstats.get("proc_ms", 0.0))
            io = self.intent_out
            cal = self.calibration.status() if self.calibration is not None else None
            last_cal = self.last_calibration
            sel = self.traces[self.cfg.pointer.mode].rel
            return {
                "state": self.clutch.state.value,
                "mode": self.cfg.pointer.mode.value,
                "style": self.cfg.pointer.style,
                "motion": {"speed_dps": sel.speed, "gain": sel.gain,
                           "still_threshold_dps": self.cfg.pointer.still_threshold_dps},
                "vision_trusted": self.vision_trusted(),
                "personal": self.personal.status() if self.personal is not None else None,
                "auto_record": {"enabled": self.auto_recorder is not None,
                                "frames": self.auto_recorder.n_frames if self.auto_recorder is not None else 0},
                "output": self.cfg.pointer.output_enabled,
                "frozen": self.scroll_hold,
                "drag_locked": self.drag_locked,
                "fusion": self.fusion_status(),
                "latency": {
                    "rtt_ms": rtt,
                    "net_oneway_ms": rtt / 2.0,
                    "sensor_half_interval_ms": sensor_half,
                    "pipeline_ms": proc,
                    "infer_ms": self.infer_ms.summary(),
                    "fusion_ms": self.fusion_ms.summary(),
                    "vision_ms": vision_ms,
                    "vision_age_ms": (now - vision.t_capture) * 1000.0 if vision is not None else None,
                    "e2e_est_ms": rtt / 2.0 + sensor_half + proc["mean"],
                },
                "rates": {"imu_hz": self.imu_rate.hz, "vision_fps": float(vstats.get("fps", 0.0))},
                "traces": {m.value: list(t.out) for m, t in self.traces.items()},
                "rays": {"ori": self.ori_ray, "fused": self.fused_ray, "imu": self.imu_ray},
                "tilt": {"landscape_deg": self.tilt_landscape, "flat_deg": self.tilt_flat,
                         "engage_deg": self.cfg.clutch.landscape_engage_deg,
                         "release_deg": self.cfg.clutch.landscape_release_deg},
                "nn": {
                    "loaded": self.intent is not None,
                    "runtime": self.intent.runtime if self.intent is not None else None,
                    "gate": self.gate,
                    "state_probs": list(io.state_probs) if io else list(DEFAULT_STATE_PROBS),
                    "omega_hat": [io.yaw_rate, io.pitch_rate] if io else None,
                    "fusion_loaded": self.fusion is not None,
                    "parallax": self.parallax, "drift": self.drift,
                },
                "vision": {
                    "enabled": self.cfg.vision.enabled,
                    "active": self.vision_active(),
                    "backend": vstats.get("backend"),
                    "camera": vstats.get("camera"),
                    "error": vstats.get("error"),
                    "hand": None if vision is None or vision.hand is None else
                    {"x": vision.hand.x, "y": vision.hand.y, "s": vision.hand.s, "conf": vision.hand.conf},
                    "face": None if vision is None or vision.face is None else
                    {"x": vision.face.x, "y": vision.face.y, "s": vision.face.s, "conf": vision.face.conf},
                    "horizontal_vote": vision.horizontal_vote if vision is not None else 0.0,
                },
                "calibration": cal,
                "calibrated": self.profile is not None,
                "calibration_report": self.profile.report if self.profile is not None else
                (last_cal.status() if last_cal is not None else None),
                "monitors": [
                    {"device": m.device, "desc": m.describe(), "primary": m.primary,
                     "rect": [m.rect.left, m.rect.top, m.rect.width, m.rect.height]}
                    for m in self.monitors
                ],
                "target_rect": [self.rect.left, self.rect.top, self.rect.width, self.rect.height],
                "target_monitor": self.cfg.pointer.target_monitor,
                "recording": self.recorder.active,
                "packets": self.packets,
                "clicks": self.clicks,
                "settings": {
                    "clutch": {k: getattr(self.cfg.clutch, k) for k in (
                        "landscape_engage_deg", "landscape_release_deg", "debounce_ms", "flat_enabled",
                        "flat_tilt_deg", "scroll_freezes_cursor")},
                    "pointer": {k: getattr(self.cfg.pointer, k) for k in (
                        "style", "point_pull_deg", "sensitivity", "still_threshold_dps", "auto_still_threshold", "precision_gain",
                        "fast_gain", "one_euro_min_cutoff", "one_euro_beta", "recoil_damping", "h_span_deg",
                        "v_span_deg", "recenter_flick_enabled")},
                    "scroll": {"natural": self.cfg.scroll.natural, "wheel_units_per_px": self.cfg.scroll.wheel_units_per_px},
                    "vision": {"enabled": self.cfg.vision.enabled},
                },
            }

    def hud_command(self, cmd: dict[str, Any]) -> dict[str, Any]:
        name = cmd.get("cmd")
        with self._lock:
            if name == "set_mode":
                try:
                    mode = PointerMode(cmd.get("mode"))
                except ValueError:
                    return {"ok": False, "error": "unknown mode"}
                if mode is PointerMode.WEBCAM_ONLY and not self.vision_active():
                    return {"ok": False, "error": "the webcam is off (turn it on in Settings > Advanced, then restart)"}
                self.cfg.pointer.mode = mode
                if self.clutch.state is ClutchState.AIMING:
                    # Switch without a jump: anchor every mode to where the cursor is now.
                    self._anchor_all(self._current_cursor_uv(), self._vision_latest(self.clock()))
                self._persist()
                return {"ok": True, "mode": mode.value}
            if name == "recenter":
                self.recenter()
                return {"ok": True}
            if name == "start_calibration":
                return self.start_calibration()
            if name == "cancel_calibration":
                self.cancel_calibration()
                return {"ok": True}
            if name == "set_output":
                on = bool(cmd.get("on"))
                self.set_output(on)
                return {"ok": True, "output": on}
            if name == "set_target_monitor":
                self.cfg.pointer.target_monitor = str(cmd.get("device", "auto"))
                self.rect = select_target(self.monitors, self.cfg.pointer.target_monitor)
                self._persist()
                return {"ok": True}
            if name == "set_setting":
                return self._set_setting(str(cmd.get("section")), str(cmd.get("key")), cmd.get("value"))
            if name == "record":
                if cmd.get("on"):
                    return {"ok": True, "path": str(self.recorder.start())}
                path = self.recorder.stop()
                return {"ok": True, "path": None if path is None else str(path)}
            if name == "finetune_now":
                if self.personal is None:
                    return {"ok": False, "error": "personal training is not available"}
                return self.personal.trigger(force=True)
            if name == "revert_personal":
                if self.personal is None:
                    return {"ok": False, "error": "personal training is not available"}
                return self.personal.revert()
            if name == "clear_calibration":
                self.profile = None
                self.mapping = RayMapping(self.cfg.pointer.h_span_deg, self.cfg.pointer.v_span_deg)
                self.cam_mapping = CamMapping()
                self.hand_ref = self.face_ref = None
                self.drift = (0.0, 0.0)
                self._configure_filters()
                self.recenter()
                return {"ok": True}
        return {"ok": False, "error": f"unknown command {name}"}

    def set_output(self, on: bool) -> None:
        with self._lock:
            self.cfg.pointer.output_enabled = on
            self.mouse.set_enabled(on)
            if on and self.clutch.state is ClutchState.AIMING:
                self._anchor_all(self._current_cursor_uv(), self._vision_latest(self.clock()))
            log.info("cursor output %s", "enabled" if on else "disabled")

    def toggle_output(self) -> None:
        self.set_output(not self.cfg.pointer.output_enabled)

    _SETTABLE = {
        "clutch": {"landscape_engage_deg", "landscape_release_deg", "debounce_ms", "flat_enabled",
                   "flat_tilt_deg", "scroll_freezes_cursor"},
        "pointer": {"style", "point_pull_deg", "sensitivity", "still_threshold_dps", "auto_still_threshold", "precision_gain",
                    "fast_gain", "one_euro_min_cutoff", "one_euro_beta", "recoil_damping", "h_span_deg",
                    "v_span_deg", "recenter_flick_enabled"},
        "scroll": {"natural", "wheel_units_per_px"},
        "vision": {"enabled"},  # turning it off applies at once; turning it on needs a restart
    }

    def _set_setting(self, section: str, key: str, value: Any) -> dict[str, Any]:
        if key not in self._SETTABLE.get(section, set()):
            return {"ok": False, "error": f"{section}.{key} is not adjustable"}
        target = getattr(self.cfg, section)
        current = getattr(target, key)
        try:
            new = bool(value) if isinstance(current, bool) else type(current)(value)
        except (TypeError, ValueError):
            return {"ok": False, "error": "bad value"}
        if key == "style" and new not in ("point", "relative", "absolute"):
            return {"ok": False, "error": "style must be point, relative or absolute"}
        if isinstance(new, float) and not math.isfinite(new):
            return {"ok": False, "error": "bad value"}
        if key == "landscape_release_deg" and new >= self.cfg.clutch.landscape_engage_deg:
            return {"ok": False, "error": "release angle must be below the engage angle"}
        if key == "landscape_engage_deg" and new <= self.cfg.clutch.landscape_release_deg:
            return {"ok": False, "error": "engage angle must be above the release angle"}
        setattr(target, key, new)
        if section == "pointer" and key == "still_threshold_dps":
            self.cfg.pointer.auto_still_threshold = False  # a manual choice wins over auto-tuning
        if section == "pointer":
            self._configure_filters()
        if section == "pointer" and key == "style" and self.clutch.state is ClutchState.AIMING:
            self._anchor_all(self._current_cursor_uv(), self._vision_latest(self.clock()))
        if section == "vision" and not self.vision_active() and self.cfg.pointer.mode is PointerMode.WEBCAM_ONLY:
            self.cfg.pointer.mode = PointerMode.FUSED_NN
        if section == "pointer" and key in ("h_span_deg", "v_span_deg") and self.profile is None:
            self.mapping = RayMapping(self.cfg.pointer.h_span_deg, self.cfg.pointer.v_span_deg)
        self._persist()
        return {"ok": True, section: {key: new}}

    def _persist(self) -> None:
        if self.persist_settings:
            save_config(self.cfg)

    def shutdown(self) -> None:
        with self._lock:
            self.mouse.release_all()
            self._flush_auto(restart=False)
            if self.recorder.active:
                self.recorder.stop()
            if self._overlay is not None:
                self._overlay.close()
                self._overlay = None
