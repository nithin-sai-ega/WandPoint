"""Hand / face / phone anchor trackers.

ClassicTracker (default, no downloads): adaptive skin model seeded from the
Haar-detected face, MOG2 motion cue, face/neck exclusion, contour scoring with
temporal consistency, plus a dark "phone sliver" detector next to the hand for
the vertical/horizontal silhouette vote.

MediaPipeTracker (optional): MediaPipe HandLandmarker when the user has placed
``hand_landmarker.task`` in ``models/``; face and phone vote reuse the classic
components.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from wandpoint.vision.types import Anchor, VisionResult

log = logging.getLogger(__name__)


class Tracker(Protocol):
    name: str

    def process(self, frame_bgr: np.ndarray, t_capture: float) -> tuple[VisionResult, np.ndarray]: ...


def _resize_mirror(frame: np.ndarray, width: int, mirror: bool) -> np.ndarray:
    h, w = frame.shape[:2]
    if w != width:
        frame = cv2.resize(frame, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)
    return cv2.flip(frame, 1) if mirror else frame


class FaceTracker:
    def __init__(self, every: int = 3) -> None:
        path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(str(path))
        if self.cascade.empty():
            raise RuntimeError(f"could not load face cascade from {path}")
        self.every = every
        self.i = 0
        self.face: Anchor | None = None
        self.miss = 0

    def update(self, small_bgr: np.ndarray) -> Anchor | None:
        self.i += 1
        if self.i % self.every and self.face is not None:
            return self.face
        h, w = small_bgr.shape[:2]
        gray = cv2.cvtColor(cv2.resize(small_bgr, (w // 2, h // 2)), cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(24, 24))
        if len(faces) == 0:
            self.miss += 1
            if self.face is not None:
                self.face.conf *= 0.8
            if self.miss > 10:
                self.face = None
            return self.face
        self.miss = 0
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3]) * 2
        new = Anchor(
            x=(x + fw / 2) / w, y=(y + fh / 2) / h, s=fw / w, conf=0.9,
            box=(int(x), int(y), int(fw), int(fh)),
        )
        if self.face is not None:
            a = 0.5
            new.x = self.face.x + a * (new.x - self.face.x)
            new.y = self.face.y + a * (new.y - self.face.y)
            new.s = self.face.s + a * (new.s - self.face.s)
        self.face = new
        return self.face


class SkinModel:
    """Gaussian skin model in (Cr, Cb) adapted from the face, compiled to a 256x256 lookup table."""

    # Neutral greys/whites sit at (128, 128); the prior keeps them well outside the 2.5-sigma ellipse.
    PRIOR_MU = np.array([152.0, 110.0])
    PRIOR_COV = np.array([[40.0, -10.0], [-10.0, 40.0]])

    def __init__(self) -> None:
        self.mu = self.PRIOR_MU.copy()
        self.cov = self.PRIOR_COV.copy()
        self.lut = self._compile()
        self.updates = 0

    def _compile(self, thresh: float = 2.5) -> np.ndarray:
        cr, cb = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
        d = np.stack([cr - self.mu[0], cb - self.mu[1]], axis=-1)
        inv = np.linalg.inv(self.cov)
        m = np.einsum("...i,ij,...j->...", d, inv, d)
        neutral = np.hypot(cr - 128.0, cb - 128.0) < 9.0  # never call grey/white/black skin
        return ((m < thresh * thresh) & ~neutral).astype(np.uint8) * 255

    def adapt(self, ycrcb: np.ndarray, face_box: tuple[int, int, int, int]) -> None:
        x, y, w, h = face_box
        roi = ycrcb[y + h // 4 : y + 3 * h // 4, x + w // 4 : x + 3 * w // 4]
        if roi.size < 30:
            return
        pix = roi.reshape(-1, 3)[:, 1:3].astype(np.float64)
        mu = pix.mean(axis=0)
        if np.hypot(mu[0] - self.PRIOR_MU[0], mu[1] - self.PRIOR_MU[1]) > 25.0:
            return  # implausible (bad lighting / false face): keep the current model
        cov = np.cov(pix.T) + np.eye(2) * 8.0
        a = 0.3 if self.updates else 1.0
        self.mu = (1 - a) * self.mu + a * mu
        self.cov = (1 - a) * self.cov + a * cov * 1.6
        self.updates += 1
        if self.updates % 5 == 1:
            self.lut = self._compile()

    def mask(self, ycrcb: np.ndarray) -> np.ndarray:
        m = self.lut[ycrcb[:, :, 1], ycrcb[:, :, 2]]
        y = ycrcb[:, :, 0]
        m[(y < 35) | (y > 245)] = 0
        return m


def phone_vote(small_bgr: np.ndarray, hand_box: tuple[int, int, int, int] | None) -> tuple[float, tuple | None]:
    """Find the dark phone 'sliver' near the hand. Wand pointing at the camera (end-on view):
    portrait shows the top edge as a horizontal sliver, landscape as a vertical one.
    Returns (vote, rotated-rect) where vote > 0 means horizontal/landscape."""
    if hand_box is None:
        return 0.0, None
    h, w = small_bgr.shape[:2]
    x, y, bw, bh = hand_box
    pad = int(max(bw, bh) * 0.6)
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)
    roi = small_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0, None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    dark = cv2.inRange(hsv, (0, 0, 0), (180, 255, 55))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_area = (bw * bh) * 0.02
    for c in contours:
        a = cv2.contourArea(c)
        if a > best_area:
            best, best_area = c, a
    if best is None or len(best) < 5:
        return 0.0, None
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(best)
    if min(rw, rh) < 2:
        return 0.0, None
    aspect = max(rw, rh) / min(rw, rh)
    if aspect < 1.8:
        return 0.0, None
    major_angle = ang if rw >= rh else ang + 90.0
    horizontal_major = abs(math.cos(math.radians(major_angle)))
    strength = min(1.0, (aspect - 1.8) / 2.0)
    vote = (1.0 - 2.0 * horizontal_major) * strength  # horizontal sliver => portrait => negative
    rect = ((cx + x0, cy + y0), (rw, rh), ang)
    return float(vote), rect


class ClassicTracker:
    name = "classic"

    def __init__(self, process_width: int = 480, mirror: bool = True) -> None:
        self.width = process_width
        self.mirror = mirror
        self.faces = FaceTracker()
        self.skin = SkinModel()
        self.bg = cv2.createBackgroundSubtractorMOG2(history=400, varThreshold=24, detectShadows=False)
        self.hand: Anchor | None = None
        self.lost = 0
        # Decaying motion history: a hand that moved in the last ~2 s still counts, a door never does.
        self.motion_hist: np.ndarray | None = None
        self.motion_decay = 0.975
        self.vote_ema = 0.0
        self.kernel_open = np.ones((3, 3), np.uint8)
        self.kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self._fps_t: float | None = None
        self.fps = 0.0
        self.last_debug: dict[str, object] = {}

    def _tick_fps(self, t: float) -> None:
        if self._fps_t is not None:
            dt = max(t - self._fps_t, 1e-3)
            self.fps += 0.1 * (1.0 / dt - self.fps)
        self._fps_t = t

    def process(self, frame_bgr: np.ndarray, t_capture: float) -> tuple[VisionResult, np.ndarray]:
        t0 = time.perf_counter()
        self._tick_fps(t_capture)
        small = _resize_mirror(frame_bgr, self.width, self.mirror)
        h, w = small.shape[:2]
        ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
        face = self.faces.update(small)
        if face is not None and face.box is not None and self.faces.i % 15 == 0:
            self.skin.adapt(ycrcb, face.box)

        skin = self.skin.mask(ycrcb)
        fg = self.bg.apply(small, learningRate=0.004)
        fg = cv2.medianBlur(fg, 5)
        if self.motion_hist is None or self.motion_hist.shape != fg.shape:
            self.motion_hist = np.zeros(fg.shape, np.float32)
        self.motion_hist *= self.motion_decay
        np.maximum(self.motion_hist, fg.astype(np.float32) * (1.0 / 255.0), out=self.motion_hist)
        motion = self.motion_hist
        if face is not None and face.box is not None:
            fx, fy, fw, fh = face.box
            cv2.rectangle(skin, (int(fx - 0.6 * fw), int(fy - 0.3 * fh)), (int(fx + 1.6 * fw), int(fy + 2.3 * fh)), 0, -1)
        skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, self.kernel_open)
        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, self.kernel_close)
        contours, _ = cv2.findContours(skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        area_img = float(w * h)
        best = None
        best_score = 0.0
        for c in contours:
            a = cv2.contourArea(c)
            if a < 0.0025 * area_img or a > 0.3 * area_img:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            blob = np.zeros((bh, bw), np.uint8)
            cv2.drawContours(blob, [c], -1, 255, -1, offset=(-x, -y))
            mot = float(cv2.mean(motion[y : y + bh, x : x + bw], mask=blob)[0])
            cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
            prox = 1.0
            near_track = False
            if self.hand is not None:
                dist = math.hypot(cx - self.hand.x, cy - self.hand.y)
                prox = math.exp(-dist / 0.15)
                near_track = dist < 0.12
            if mot < 0.03 and not near_track:
                continue  # static skin-coloured surface (wood, walls)
            if y <= 1 and y + bh >= h - 1:
                continue  # spans the whole frame height: furniture/door, not a hand
            hull = cv2.convexHull(c)
            solidity = a / max(cv2.contourArea(hull), 1.0)
            size_score = math.sqrt(a / area_img)
            if face is not None:
                # Hands are comparable in size to the face; penalise huge/tiny blobs.
                ratio = math.sqrt(a) / max(face.s * w, 1.0)
                size_score *= math.exp(-((math.log(max(ratio, 1e-3)) - math.log(0.9)) ** 2) / 0.8)
            score = size_score * (0.15 + mot) * (0.5 + solidity) * (0.3 + prox)
            if score > best_score:
                best, best_score = (c, a, solidity, (x, y, bw, bh), mot), score

        hand: Anchor | None = None
        if best is not None:
            c, a, solidity, box, mot = best
            m = cv2.moments(c)
            cx = m["m10"] / max(m["m00"], 1e-6) / w
            cy = m["m01"] / max(m["m00"], 1e-6) / h
            angle, aspect = 0.0, 1.0
            if len(c) >= 5:
                (_, _), (ma, mi), ang = cv2.fitEllipse(c)
                aspect = max(ma, mi) / max(min(ma, mi), 1e-3)
                angle = (ang + 90.0) % 180.0 if ma < mi else ang % 180.0
            stability = 1.0
            if self.hand is not None:
                stability = math.exp(-math.hypot(cx - self.hand.x, cy - self.hand.y) / 0.1)
            conf = max(0.0, min(1.0, 0.2 + 0.3 * solidity + 0.25 * stability + 0.25 * min(1.0, mot * 2)))
            s = math.sqrt(a) / w
            if self.hand is not None and self.lost == 0:
                al = 0.65
                cx = self.hand.x + al * (cx - self.hand.x)
                cy = self.hand.y + al * (cy - self.hand.y)
                s = self.hand.s + 0.3 * (s - self.hand.s)
            hand = Anchor(cx, cy, s, conf, angle, aspect, box)
            self.lost = 0
        elif self.hand is not None and self.lost < 4:
            self.lost += 1
            hand = Anchor(self.hand.x, self.hand.y, self.hand.s, self.hand.conf * 0.6,
                          self.hand.angle_deg, self.hand.aspect, self.hand.box)
        else:
            self.lost += 1
        self.hand = hand

        vote, phone_rect = phone_vote(small, hand.box if hand is not None else None)
        if hand is not None:
            vote *= hand.conf
        self.vote_ema += 0.3 * (vote - self.vote_ema)
        vote = self.vote_ema
        result = VisionResult(
            t_capture=t_capture, hand=hand, face=face,
            proc_ms=(time.perf_counter() - t0) * 1000.0, fps=self.fps, backend=self.name,
            frame_w=w, frame_h=h, horizontal_vote=vote,
        )
        self.last_debug = {"phone_rect": phone_rect}
        return result, small


class MediaPipeTracker:
    name = "mediapipe"

    def __init__(self, model_path: Path, process_width: int = 480, mirror: bool = True) -> None:
        from mediapipe import Image, ImageFormat
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision as mpv

        self._Image, self._fmt = Image, ImageFormat
        opts = mpv.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=mpv.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = mpv.HandLandmarker.create_from_options(opts)
        self.width = process_width
        self.mirror = mirror
        self.faces = FaceTracker()
        self.fps = 0.0
        self._fps_t: float | None = None
        self._ts_ms = 0
        self.last_debug: dict[str, object] = {}

    def process(self, frame_bgr: np.ndarray, t_capture: float) -> tuple[VisionResult, np.ndarray]:
        t0 = time.perf_counter()
        if self._fps_t is not None:
            self.fps += 0.1 * (1.0 / max(t_capture - self._fps_t, 1e-3) - self.fps)
        self._fps_t = t_capture
        small = _resize_mirror(frame_bgr, self.width, self.mirror)
        h, w = small.shape[:2]
        face = self.faces.update(small)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        self._ts_ms = max(self._ts_ms + 1, int(t_capture * 1000))
        res = self.landmarker.detect_for_video(self._Image(image_format=self._fmt.SRGB, data=rgb), self._ts_ms)
        hand: Anchor | None = None
        if res.hand_landmarks:
            lm = res.hand_landmarks[0]
            pts = np.array([[p.x, p.y] for p in lm])
            palm = pts[[0, 5, 9, 13, 17]].mean(axis=0)
            size = float(np.linalg.norm(pts[0] - pts[9]))
            score = float(res.handedness[0][0].score) if res.handedness else 0.8
            x0, y0 = (pts.min(axis=0) * [w, h]).astype(int)
            x1, y1 = (pts.max(axis=0) * [w, h]).astype(int)
            hand = Anchor(float(palm[0]), float(palm[1]), size, score, box=(int(x0), int(y0), int(x1 - x0), int(y1 - y0)))
        vote, phone_rect = phone_vote(small, hand.box if hand is not None else None)
        if hand is not None:
            vote *= hand.conf
        self.last_debug = {"phone_rect": phone_rect}
        return VisionResult(
            t_capture=t_capture, hand=hand, face=face, proc_ms=(time.perf_counter() - t0) * 1000.0,
            fps=self.fps, backend=self.name, frame_w=w, frame_h=h, horizontal_vote=vote,
        ), small


def make_tracker(backend: str, process_width: int, mirror: bool, mediapipe_model: Path) -> Tracker:
    if backend in ("auto", "mediapipe") and mediapipe_model.exists():
        try:
            return MediaPipeTracker(mediapipe_model, process_width, mirror)
        except (ImportError, RuntimeError, ValueError) as exc:
            log.warning("MediaPipe tracker unavailable (%s); using classic tracker", exc)
    elif backend == "mediapipe":
        log.warning("MediaPipe model %s not found; using classic tracker", mediapipe_model)
    return ClassicTracker(process_width, mirror)


def annotate(small: np.ndarray, res: VisionResult, overlay: dict[str, object], debug: dict[str, object]) -> np.ndarray:
    img = small.copy()
    h, w = img.shape[:2]
    if res.face is not None and res.face.box is not None:
        x, y, fw, fh = res.face.box
        cv2.rectangle(img, (x, y), (x + fw, y + fh), (255, 200, 60), 1)
    phone_rect = debug.get("phone_rect")
    if phone_rect is not None:
        box = cv2.boxPoints(phone_rect).astype(np.int32)  # type: ignore[arg-type]
        cv2.polylines(img, [box], True, (60, 180, 255), 1)
    if res.hand is not None:
        hx, hy = int(res.hand.x * w), int(res.hand.y * h)
        if res.hand.box is not None:
            x, y, bw, bh = res.hand.box
            cv2.rectangle(img, (x, y), (x + bw, y + bh), (90, 220, 120), 1)
        cv2.circle(img, (hx, hy), 6, (90, 220, 120), -1)
        dyaw = float(overlay.get("dyaw", 0.0))  # type: ignore[arg-type]
        dpitch = float(overlay.get("dpitch", 0.0))  # type: ignore[arg-type]
        k = 4.0
        tip = (int(hx - dyaw * k), int(hy - dpitch * k))
        cv2.arrowedLine(img, (hx, hy), tip, (255, 120, 80), 2, tipLength=0.25)
        bar = int(60 * res.hand.conf)
        cv2.rectangle(img, (hx - 30, hy + 14), (hx - 30 + bar, hy + 18), (90, 220, 120), -1)
    # mini-map of the target monitor with the current cursor estimate
    uv = overlay.get("uv", (0.5, 0.5))
    mw, mh = 96, 54
    ox, oy = w - mw - 8, h - mh - 8
    cv2.rectangle(img, (ox, oy), (ox + mw, oy + mh), (200, 200, 200), 1)
    u, v = uv  # type: ignore[misc]
    cv2.circle(img, (ox + int(min(max(u, 0), 1) * mw), oy + int(min(max(v, 0), 1) * mh)), 3, (80, 160, 255), -1)
    text = f"{overlay.get('mode', '')}  {overlay.get('state', '')}  {res.fps:4.1f}fps  {res.proc_ms:4.1f}ms  {res.backend}"
    cv2.putText(img, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
    return img
