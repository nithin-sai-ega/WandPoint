"""Threaded webcam capture + tracking, decoupled from the IMU/inference loop."""

from __future__ import annotations

import logging
import sys
import threading
import time
from typing import Any, Callable, Protocol

import cv2
import numpy as np

from wandpoint import REPO_ROOT
from wandpoint.config import VisionConfig
from wandpoint.vision.tracker import Tracker, annotate, make_tracker
from wandpoint.vision.types import VisionResult

log = logging.getLogger(__name__)


class FrameSource(Protocol):
    name: str

    def read(self) -> tuple[bool, np.ndarray | None]: ...
    def release(self) -> None: ...


def list_cameras() -> list[str]:
    """DirectShow device names; list index == cv2.CAP_DSHOW index."""
    if sys.platform != "win32":
        return []
    try:
        # comtypes initialises COM for the importing thread; call this from the main thread.
        from pygrabber.dshow_graph import FilterGraph

        return list(FilterGraph().get_input_devices())
    except (ImportError, OSError) as exc:
        log.warning("could not enumerate cameras (%s)", exc)
        return []


def resolve_camera(cfg: VisionConfig) -> tuple[int, str]:
    names = list_cameras()
    if cfg.camera_index >= 0:
        return cfg.camera_index, names[cfg.camera_index] if cfg.camera_index < len(names) else f"#{cfg.camera_index}"
    hint = cfg.camera_name_hint.lower()
    for i, n in enumerate(names):
        if hint and hint in n.lower():
            return i, n
    # Prefer anything that is not the laptop's integrated/IR camera.
    for i, n in enumerate(names):
        if "integrated" not in n.lower() and " ir " not in f" {n.lower()} ":
            return i, n
    return 0, names[0] if names else "#0"


class OpenCVSource:
    def __init__(self, index: int, name: str, width: int, height: int, fps: int, exposure: float = 0.0) -> None:
        self.name = name
        api = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, api)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {name} (index {index})")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # honoured by cameras that support it
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if exposure < 0:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # DirectShow: 0.25 = manual
            self.cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        else:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
        self.actual = (
            int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            float(self.cap.get(cv2.CAP_PROP_FPS)),
        )
        log.info("camera %s opened at %dx%d @ %.0f fps", name, *self.actual)

    def read(self) -> tuple[bool, np.ndarray | None]:
        return self.cap.read()

    def release(self) -> None:
        self.cap.release()


class SyntheticSource:
    """Renders a face and a moving skin-coloured hand holding a dark phone (tests and demos)."""

    def __init__(
        self, width: int = 640, height: int = 360, fps: float = 30.0, horizontal: bool = False, draw_face: bool = False
    ) -> None:
        self.name = "synthetic"
        self.w, self.h, self.fps = width, height, fps
        self.t = 0.0
        self.horizontal = horizontal
        self.draw_face = draw_face
        self.hand_xy = (0.6, 0.7)  # in *unmirrored* normalised coordinates
        self._next = time.perf_counter()

    def read(self) -> tuple[bool, np.ndarray | None]:
        now = time.perf_counter()
        if now < self._next:
            time.sleep(self._next - now)
        self._next = max(self._next + 1.0 / self.fps, time.perf_counter())
        self.t += 1.0 / self.fps
        img = np.full((self.h, self.w, 3), (70, 80, 90), np.uint8)
        skin = (120, 150, 205)  # BGR, YCrCb ~ (163, 152, 105)
        if self.draw_face:
            cv2.ellipse(img, (int(self.w * 0.3), int(self.h * 0.3)), (int(self.w * 0.06), int(self.h * 0.13)),
                        0, 0, 360, skin, -1)
        hx = self.hand_xy[0] + 0.05 * np.sin(self.t * 1.3)
        hy = self.hand_xy[1] + 0.03 * np.cos(self.t * 0.9)
        c = (int(hx * self.w), int(hy * self.h))
        cv2.ellipse(img, c, (int(self.w * 0.05), int(self.h * 0.09)), 10, 0, 360, skin, -1)
        pw, ph = (int(self.w * 0.012), int(self.w * 0.07)) if self.horizontal else (int(self.w * 0.07), int(self.w * 0.012))
        cv2.rectangle(img, (c[0] - pw // 2, c[1] - int(self.h * 0.1) - ph // 2),
                      (c[0] + pw // 2, c[1] - int(self.h * 0.1) + ph // 2), (15, 15, 15), -1)
        return True, img

    def release(self) -> None:
        return None


class CameraThread:
    """Owns the capture device and tracker in a dedicated thread; exposes the latest result lock-free."""

    def __init__(
        self,
        cfg: VisionConfig,
        on_frame: Callable[[], None] | None = None,
        source_factory: Callable[[], FrameSource] | None = None,
        tracker: Tracker | None = None,
    ) -> None:
        self.cfg = cfg
        self.on_frame = on_frame
        self._source_factory = source_factory
        self._tracker = tracker
        self._latest: VisionResult | None = None
        self._jpeg: bytes | None = None
        self._overlay: dict[str, Any] = {}
        self._hud_wanted_until = 0.0
        self._last_jpeg_t = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self.error: str | None = None
        self.camera_name: str | None = None
        self.frames = 0
        self.backend: str | None = None

    # -------------------------------------------------- VisionProvider API
    def latest(self) -> VisionResult | None:
        return self._latest

    def set_overlay(self, info: dict[str, Any]) -> None:
        self._overlay = info

    def stats(self) -> dict[str, Any]:
        r = self._latest
        return {
            "fps": r.fps if r else 0.0,
            "proc_ms": r.proc_ms if r else 0.0,
            "backend": self.backend,
            "camera": self.camera_name,
            "error": self.error,
            "frames": self.frames,
        }

    def jpeg(self) -> bytes | None:
        self._hud_wanted_until = time.perf_counter() + 2.0
        return self._jpeg

    # ---------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._source_factory is None:
            # Enumerate DirectShow devices on the caller's thread (COM apartment already set up there).
            index, name = resolve_camera(self.cfg)
            cfg = self.cfg
            self._source_factory = lambda: OpenCVSource(index, name, cfg.width, cfg.height, cfg.fps, cfg.exposure)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _open(self) -> FrameSource:
        if self._source_factory is not None:
            return self._source_factory()
        index, name = resolve_camera(self.cfg)
        return OpenCVSource(index, name, self.cfg.width, self.cfg.height, self.cfg.fps, self.cfg.exposure)

    def _run(self) -> None:
        try:
            source = self._open()
            tracker = self._tracker or make_tracker(
                self.cfg.backend, self.cfg.process_width, self.cfg.mirror, REPO_ROOT / self.cfg.mediapipe_model
            )
        except (RuntimeError, OSError, cv2.error) as exc:
            self.error = str(exc)
            log.error("vision disabled: %s", exc)
            return
        self.camera_name = source.name
        self.backend = tracker.name
        failures = 0
        try:
            while not self._stop.is_set():
                ok, frame = source.read()
                t = time.perf_counter()
                if not ok or frame is None:
                    failures += 1
                    if failures in (1, 30):
                        log.warning("camera read failed (%d)", failures)
                    if failures > 90:
                        self.error = "camera stopped delivering frames"
                        break
                    time.sleep(0.03)
                    continue
                failures = 0
                result, small = tracker.process(frame, t)
                self._latest = result
                self.frames += 1
                if self.on_frame is not None:
                    self.on_frame()
                if t < self._hud_wanted_until and t - self._last_jpeg_t >= 1.0 / 20.0:
                    self._last_jpeg_t = t
                    img = annotate(small, result, self._overlay, getattr(tracker, "last_debug", {}))
                    ok_enc, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.cfg.hud_jpeg_quality])
                    if ok_enc:
                        self._jpeg = buf.tobytes()
        finally:
            source.release()


def preview(cfg: VisionConfig, seconds: float = 0.0) -> None:
    """Milestone-3 standalone check: live window with the anchor overlay (press q to quit)."""
    cam = CameraThread(cfg)
    cam.start()
    t_end = time.perf_counter() + seconds if seconds > 0 else float("inf")
    try:
        while time.perf_counter() < t_end:
            jpg = cam.jpeg()
            if cam.error:
                print(f"camera error: {cam.error}")
                break
            if jpg is not None:
                img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                cv2.imshow("WandPoint vision", img)
            if (cv2.waitKey(15) & 0xFF) == ord("q"):
                break
    finally:
        cam.stop()
        cv2.destroyAllWindows()


__all__ = ["CameraThread", "SyntheticSource", "OpenCVSource", "list_cameras", "resolve_camera", "preview"]
