"""Vision data types shared by trackers, the camera thread and the engine."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class Anchor:
    x: float  # normalised image x in [0, 1] (mirrored so the user's right is image right)
    y: float  # normalised image y in [0, 1] (down)
    s: float  # apparent size (fraction of image width): distance proxy
    conf: float  # [0, 1]
    angle_deg: float = 0.0  # major-axis angle of the silhouette (0 = horizontal)
    aspect: float = 1.0  # major / minor axis
    box: tuple[int, int, int, int] | None = None  # x, y, w, h in processed-frame pixels


@dataclass(slots=True)
class VisionResult:
    t_capture: float  # perf_counter when the frame was read
    hand: Anchor | None
    face: Anchor | None
    proc_ms: float
    fps: float
    backend: str
    frame_w: int
    frame_h: int
    horizontal_vote: float = 0.0  # -1 vertical .. +1 horizontal (phone/hand silhouette)
    extras: dict[str, float] = field(default_factory=dict)
