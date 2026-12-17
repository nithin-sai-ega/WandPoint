"""Full-screen 9-point calibration overlay on the target monitor (Tkinter, own thread)."""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from typing import Callable

from wandpoint.desktop.monitors import Rect, set_dpi_awareness

log = logging.getLogger(__name__)

BG = "#05070a"
ACCENT = "#4da3ff"
DONE = "#3ccf7a"
TEXT = "#e8ebf0"
MUTED = "#7d8592"


class TkCalibrationOverlay:
    """All Tk calls happen on the overlay's own thread; the engine talks to it through a queue."""

    def __init__(self, on_cancel: Callable[[], None]) -> None:
        self.on_cancel = on_cancel
        self._q: queue.Queue[tuple[str, tuple]] = queue.Queue()
        self._thread: threading.Thread | None = None

    # ----------------------------------------------------------- engine API
    def show(self, rect: Rect, targets: tuple[tuple[float, float], ...]) -> None:
        self._thread = threading.Thread(target=self._run, args=(rect, targets), name="calibration-ui", daemon=True)
        self._thread.start()

    def set_index(self, index: int) -> None:
        self._q.put(("index", (index,)))

    def show_message(self, text: str, close_after_s: float) -> None:
        self._q.put(("message", (text, close_after_s)))

    def close(self) -> None:
        self._q.put(("close", ()))

    # ------------------------------------------------------------ Tk thread
    def _run(self, rect: Rect, targets: tuple[tuple[float, float], ...]) -> None:
        import tkinter as tk

        set_dpi_awareness()
        root = tk.Tk()
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.configure(bg=BG, cursor="none")
        root.geometry(f"{rect.width}x{rect.height}+{rect.left}+{rect.top}")
        canvas = tk.Canvas(root, width=rect.width, height=rect.height, bg=BG, highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        scale = rect.height / 1080.0
        state = {"index": 0, "message": None, "close_at": None, "flash": 0.0}
        t0 = time.perf_counter()

        def cancel(_evt: object = None) -> None:
            self.on_cancel()
            root.destroy()

        root.bind("<Escape>", cancel)
        root.focus_force()

        def draw() -> None:
            try:
                while True:
                    kind, args = self._q.get_nowait()
                    if kind == "index":
                        state["index"] = args[0]
                        state["flash"] = time.perf_counter()
                    elif kind == "message":
                        state["message"] = args[0]
                        state["close_at"] = time.perf_counter() + args[1] if args[1] > 0 else None
                    elif kind == "close":
                        root.destroy()
                        return
            except queue.Empty:
                pass
            now = time.perf_counter()
            if state["close_at"] is not None and now >= state["close_at"]:
                root.destroy()
                return
            canvas.delete("all")
            w, h = rect.width, rect.height
            idx = int(state["index"])
            for i, (u, v) in enumerate(targets):
                x, y = u * w, v * h
                if i < idx:
                    r = 9 * scale
                    canvas.create_oval(x - r, y - r, x + r, y + r, fill=DONE, outline="")
                elif i == idx and state["message"] is None:
                    pulse = 0.5 + 0.5 * math.sin((now - t0) * 6.0)
                    ring = (34 + 14 * pulse) * scale
                    canvas.create_oval(x - ring, y - ring, x + ring, y + ring, outline=ACCENT, width=max(2, 3 * scale))
                    core = 10 * scale
                    canvas.create_oval(x - core, y - core, x + core, y + core, fill=ACCENT, outline="")
                    canvas.create_line(x - 60 * scale, y, x - 22 * scale, y, fill=ACCENT, width=2)
                    canvas.create_line(x + 22 * scale, y, x + 60 * scale, y, fill=ACCENT, width=2)
                    canvas.create_line(x, y - 60 * scale, x, y - 22 * scale, fill=ACCENT, width=2)
                    canvas.create_line(x, y + 22 * scale, x, y + 60 * scale, fill=ACCENT, width=2)
                else:
                    r = 6 * scale
                    canvas.create_oval(x - r, y - r, x + r, y + r, outline=MUTED, width=1)
            if now - float(state["flash"]) < 0.15:
                canvas.create_rectangle(0, 0, w, h, outline=DONE, width=int(8 * scale))
            title = state["message"] or f"Point the phone at the blue target and tap LEFT   ({idx + 1}/{len(targets)})"
            canvas.create_text(w / 2, h * 0.30 if state["message"] is None else h / 2, text=title, fill=TEXT,
                               font=("Segoe UI", int(22 * scale), "bold"))
            if state["message"] is None:
                canvas.create_text(w / 2, h * 0.30 + 40 * scale,
                                   text="Hold the wand steady for a moment before each tap  ·  Esc to cancel",
                                   fill=MUTED, font=("Segoe UI", int(14 * scale)))
            root.after(16, draw)

        draw()
        try:
            root.mainloop()
        except tk.TclError as exc:
            log.warning("calibration overlay closed: %s", exc)
