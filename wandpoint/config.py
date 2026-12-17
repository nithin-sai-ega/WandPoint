"""Typed configuration with JSON persistence.

Defaults live in the dataclasses below. User overrides (including changes made
live from the HUD) are persisted to ``.wandpoint/settings.json`` and merged on
startup, so the repo never needs editing to tune the system.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, TypeVar

from wandpoint import STATE_DIR

log = logging.getLogger(__name__)

SETTINGS_VERSION = 5


class PointerMode(str, Enum):
    FUSED_NN = "FUSED_NN"
    IMU_ONLY = "IMU_ONLY"
    WEBCAM_ONLY = "WEBCAM_ONLY"


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    https_port: int = 8443
    http_port: int = 8080
    cert_dir: str = str(STATE_DIR / "certs")
    status_hz: float = 5.0
    hud_hz: float = 15.0


@dataclass
class ClutchConfig:
    # Landscape pause: angle of the phone's short (x) axis above horizontal.
    landscape_engage_deg: float = 55.0
    landscape_release_deg: float = 35.0
    debounce_ms: float = 150.0
    # Vision vote: how far a confident webcam silhouette may shift the engage angle.
    vision_vote_deg: float = 6.0
    # Flat pause: phone lying (nearly) flat and at rest, e.g. set down on the desk.
    flat_enabled: bool = True
    flat_tilt_deg: float = 10.0
    flat_still_gyro_dps: float = 0.8
    flat_still_acc_ms2: float = 0.06
    flat_still_ms: float = 600.0
    flat_release_gyro_dps: float = 6.0
    # Cursor is frozen while the thumb is on the scroll pad (and during momentum).
    scroll_freezes_cursor: bool = True


@dataclass
class PointerConfig:
    mode: PointerMode = PointerMode.FUSED_NN
    target_monitor: str = "auto"  # "auto" (largest), "primary", "all", or a device name like \\.\DISPLAY2
    # "point": cursor follows where the phone points, locks while you hold still, slows for fine moves.
    # "relative": pure air mouse (cursor moves by how much you turn; dead zone + acceleration).
    # "absolute": laser pointer (cursor sits exactly where the phone points; shows hand sway).
    style: str = "point"
    point_pull_deg: float = 1.2  # point style: degrees of quick turning that close ~63% of the gap
    sensitivity: float = 1.0  # relative style: multiplies the turn-to-cursor gain
    still_threshold_dps: float = 2.0  # relative style: hand speed below which the cursor holds still
    auto_still_threshold: bool = True  # let personal training tune still_threshold_dps from your clicks
    precision_gain: float = 0.35  # relative style: gain for slow moves (fine control)
    fast_gain: float = 1.6  # relative style: gain for quick flicks
    h_span_deg: float = 40.0  # wand yaw sweep that covers the monitor width (pre-calibration)
    v_span_deg: float = 24.0
    one_euro_min_cutoff: float = 1.0
    one_euro_beta: float = 8.0
    one_euro_d_cutoff: float = 1.0
    recoil_damping: float = 0.92  # fraction of velocity removed when the recoil gate is fully open
    orientation_pull_tau_s: float = 0.6  # complementary pull of the gyro-integrated ray to iOS attitude
    drift_tau_s: float = 2.5  # webcam drift observer time constant
    recenter_flick_enabled: bool = False
    recenter_flick_threshold: float = 0.92
    output_enabled: bool = True
    toggle_hotkey: str = "ctrl+alt+w"


@dataclass
class ScrollConfig:
    natural: bool = True
    wheel_units_per_px: float = 2.4  # 120 units = one classic wheel notch
    hwheel_units_per_px: float = 2.4


@dataclass
class VisionConfig:
    # Off by default: at a desk the phone is out of the webcam's view, so the camera never earned
    # trust in calibration and only added noise (a sideways-phone vote nudging the pause angle).
    # Turn on (and restart) to use it when standing back from the screen in laser-pointer style.
    enabled: bool = False
    camera_name_hint: str = "Brio"
    camera_index: int = -1  # -1 = resolve by name hint, else explicit DirectShow index
    # The Brio 101 only negotiates YUY2 through DirectShow, which caps larger modes at 5 fps.
    # 640x360 keeps 30 fps *and* the sensor's full 16:9 width (640x480 is a centre crop: ~25% narrower).
    width: int = 640
    height: int = 360
    fps: int = 30
    # Manual exposure (log2 seconds, DirectShow units). Auto exposure in dim rooms stretches frames
    # to 1/16 s and halves the frame rate; -5 (~31 ms) or -6 (~16 ms) holds 30 fps. 0 = leave on auto.
    exposure: float = -5.0
    process_width: int = 480
    backend: str = "auto"  # "auto" | "classic" | "mediapipe"
    mediapipe_model: str = "models/hand_landmarker.task"
    mirror: bool = True
    hud_jpeg_quality: int = 70


@dataclass
class MLConfig:
    checkpoint_dir: str = "checkpoints"
    window: int = 24
    torch_threads: int = 1
    runtime: str = "auto"  # "auto" | "torch" | "onnx"
    # Everyday use is recorded (sensor features, clicks, cursor - never camera images) to
    # .wandpoint/recordings/auto so the intent model can be fine-tuned on your own hand.
    auto_record: bool = True
    auto_record_cap_mb: float = 300.0
    auto_finetune: bool = True
    finetune_min_new_minutes: float = 10.0  # retrain after this much new aiming time


@dataclass
class AppConfig:
    settings_version: int = SETTINGS_VERSION
    server: ServerConfig = field(default_factory=ServerConfig)
    clutch: ClutchConfig = field(default_factory=ClutchConfig)
    pointer: PointerConfig = field(default_factory=PointerConfig)
    scroll: ScrollConfig = field(default_factory=ScrollConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    ml: MLConfig = field(default_factory=MLConfig)

    def to_dict(self) -> dict[str, Any]:
        return _to_jsonable(asdict(self))


T = TypeVar("T")


def migrate_settings(data: dict[str, Any]) -> dict[str, Any]:
    """Bring a saved settings.json up to date. Saved files hold every value, so changed defaults
    would otherwise never reach existing installs."""
    version = int(data.get("settings_version", 1))
    if version < 2:
        vision = data.get("vision", {})
        if vision.get("width") == 640 and vision.get("height") == 480:  # old cropped default
            vision["width"], vision["height"] = 640, 360
    if version < 3:
        pointer = data.get("pointer", {})
        if pointer.get("style") == "relative":  # the v2 default, not a user choice
            pointer["style"] = "point"
    if version < 4:
        pointer = data.get("pointer", {})
        if pointer.get("point_pull_deg") == 2.5:  # the v3 default: quick moves landed short of the phone
            pointer["point_pull_deg"] = 1.2
    if version < 5:
        vision = data.get("vision", {})
        if vision.get("enabled") is True:  # the v4 default (there was no switch for it), not a user choice
            vision["enabled"] = False
    if version < SETTINGS_VERSION:
        log.info("migrated settings from version %d to %d", version, SETTINGS_VERSION)
    data["settings_version"] = SETTINGS_VERSION
    return data


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_jsonable(v) for v in obj]
    return obj


def _coerce(target_type: Any, value: Any) -> Any:
    if isinstance(target_type, type) and issubclass(target_type, Enum):
        return target_type(value)
    if target_type is bool:
        return bool(value)
    if target_type is int:
        return int(value)
    if target_type is float:
        return float(value)
    if target_type is str:
        return str(value)
    return value


def merge_into(obj: T, data: dict[str, Any]) -> T:
    """Recursively merge a plain dict into a dataclass instance (unknown keys are ignored)."""
    type_hints = {f.name: f for f in fields(obj)}  # type: ignore[arg-type]
    for key, value in data.items():
        if key not in type_hints:
            log.warning("ignoring unknown config key %s", key)
            continue
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            merge_into(current, value)
        else:
            setattr(obj, key, _coerce(type(current), value))
    return obj


DEFAULT_SETTINGS_PATH = STATE_DIR / "settings.json"


def load_config(path: Path | None = None) -> AppConfig:
    cfg = AppConfig()
    p = path or DEFAULT_SETTINGS_PATH
    if p.exists():
        try:
            merge_into(cfg, migrate_settings(json.loads(p.read_text(encoding="utf-8"))))
            log.info("loaded settings from %s", p)
        except (json.JSONDecodeError, ValueError) as exc:
            log.error("could not parse %s (%s); using defaults", p, exc)
    return cfg


def save_config(cfg: AppConfig, path: Path | None = None) -> Path:
    p = path or DEFAULT_SETTINGS_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    return p
