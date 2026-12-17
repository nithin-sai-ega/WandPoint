"""Personal fine-tuning of the IMU intent TCN on your own everyday use.

No special training session is needed. Everyday use already labels itself:

* **Intended motion.** Offline, the whole recording is available, so the turn rate you meant can be
  estimated with a *non-causal* (zero-phase) smoother that sees both past and future. Tremor and
  sensor noise average out, real moves keep their shape. The live model only sees the past, so it
  learns to produce, in real time, what the smoother produces with hindsight.
* **Click recoil.** Every button press is timestamped. The jolt that follows is cut out and bridged
  by interpolating the motion just before and just after it. The recoil gate is labelled from how
  far the raw signal departs from that bridge, so the model learns your thumb's real jolt.
* **Intent state.** The rule-based clutch decided when you rotated to landscape. With hindsight
  the frames just before each pause are labelled too, so the model learns to anticipate it.

Real windows are mixed 1:1 with fresh synthetic ones so rare cases (flicks, near-miss rotations)
are not forgotten. A new model replaces the current one only if it is better on *held-out* real
data you did not train on and has not regressed on synthetic checks. Every accepted model is kept
in ``.wandpoint/models/history`` and ``revert`` goes back to the shipped baseline.

The same data also measures your hand: the speed of the "hover" just before each click sets the
relative pointer's stillness threshold, so the dead zone fits your hand rather than an average one.
"""

from __future__ import annotations

import copy
import ctypes
import json
import logging
import math
import shutil
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

from wandpoint import STATE_DIR
from wandpoint.ml.features import RATE_SCALE
from wandpoint.ml.inference import load_tcn
from wandpoint.ml.models import IMUIntentTCN
from wandpoint.ml.synth import synth_imu_sequence, window_dataset
from wandpoint.ml.train import TCN_FILE, _cosine, evaluate_tcn, export_tcn_onnx, imu_loss
from wandpoint.recorder import AUTO_DIR, RECORDINGS_DIR

log = logging.getLogger(__name__)

PERSONAL_DIR = STATE_DIR / "models"
HISTORY_DIR = PERSONAL_DIR / "history"
STATUS_FILE = PERSONAL_DIR / "personal.json"

STATE_AIMING, STATE_PAUSED_H = 0, 1  # indices in ClutchState
RECOIL_MAX = 9  # samples (~150 ms at 60 Hz) a thumb-tap jolt may last
SMOOTH_SIGMA = 2.5  # samples (~40 ms): zero-phase smoother for the intended-rate target
HOVER_SIGMA = 5.0  # samples: comparable to the live pointer's two-stage stillness filter
DEBOUNCE_SAMPLES = 9  # the clutch confirms landscape ~150 ms after the turn; label it earlier
SEGMENT_GAP_S = 0.25
MIN_SEGMENT = 48
NOMINAL_HZ = 60.0


def personal_tcn_path() -> Path:
    return PERSONAL_DIR / TCN_FILE


def recording_files(dirs: tuple[Path, ...] = (AUTO_DIR, RECORDINGS_DIR)) -> list[Path]:
    files: list[Path] = []
    for d in dirs:
        if d.exists():
            files += sorted(d.glob("*.npz"))
    return sorted(set(files), key=lambda p: p.stat().st_mtime)


# ------------------------------------------------------------------ data
@dataclass
class RealSegment:
    feat: np.ndarray  # (N, 14) float32 TCN features exactly as the live engine computed them
    state: np.ndarray  # (N,) clutch state index
    t: np.ndarray  # (N,) receive time (s)
    source: str = ""


def load_segments(paths: list[Path]) -> list[RealSegment]:
    segs: list[RealSegment] = []
    for p in paths:
        try:
            d = np.load(p, allow_pickle=False)
            if not {"feat", "state", "t", "gyro_conv"} <= set(d.files):
                # Before feature logging, or before the gyro axis-order fix (iPhone features scrambled).
                continue
            feat = np.asarray(d["feat"], dtype=np.float32)
            state = np.asarray(d["state"]).astype(np.int64)
            t = np.asarray(d["t"], dtype=np.float64)
        except (OSError, ValueError, KeyError) as exc:
            log.warning("skipping unreadable recording %s (%s)", p.name, exc)
            continue
        if len(t) < MIN_SEGMENT or feat.ndim != 2:
            continue
        breaks = np.flatnonzero((np.diff(t) > SEGMENT_GAP_S) | (np.diff(t) <= 0)) + 1
        for a, b in zip(np.r_[0, breaks], np.r_[breaks, len(t)]):
            if b - a >= MIN_SEGMENT and np.isfinite(feat[a:b]).all():
                segs.append(RealSegment(feat[a:b], state[a:b], t[a:b], p.name))
    return segs


def gaussian_smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    """Zero-phase Gaussian smoothing along axis 0 with reflected edges."""
    r = max(int(math.ceil(3 * sigma)), 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(x, ((r, r), (0, 0)), mode="reflect") if len(x) > r else np.pad(x, ((r, r), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(x.shape[1])], axis=1)


@dataclass
class Labeled:
    feat: np.ndarray
    omega: np.ndarray  # (N, 2) target / RATE_SCALE
    gate: np.ndarray  # (N,)
    state: np.ndarray  # (N,) 0/1, -1 = not a TCN state (flat on desk etc.)
    raw: np.ndarray  # (N, 2) raw rate / RATE_SCALE
    onsets: np.ndarray
    hover_speed: np.ndarray  # smoothed speed (deg/s) in the 50-300 ms before each click


def label_segment(seg: RealSegment) -> Labeled:
    n = len(seg.feat)
    raw = seg.feat[:, :2].astype(np.float64) * RATE_SCALE
    onsets = np.flatnonzero((seg.feat[:, 11] > 0.5) | (seg.feat[:, 12] > 0.5))
    clean = raw.copy()
    zone = np.zeros(n, dtype=bool)
    for i0 in onsets:
        a, b = max(i0 - 1, 0), min(i0 + RECOIL_MAX, n - 1)
        pre = raw[max(a - 3, 0):a].mean(axis=0) if a > 0 else raw[a]
        post = raw[b + 1:b + 4].mean(axis=0) if b + 1 < n else raw[b]
        clean[a:b + 1] = np.linspace(pre, post, b - a + 1)
        zone[a:b + 1] = True
    smooth = gaussian_smooth(clean, SMOOTH_SIGMA)
    resid = np.linalg.norm(raw - smooth, axis=1)
    noise = float(np.median(resid[~zone])) if (~zone).any() else float(np.median(resid))
    thr = max(3.0 * noise, 1.5)
    gate = np.zeros(n, dtype=np.float32)
    for i0 in onsets:
        length = 0
        for k in range(RECOIL_MAX + 1):
            if i0 + k < n and resid[i0 + k] > thr:
                length = k + 1
        gate[i0:i0 + max(length, 3)] = 1.0
    state = np.full(n, -1, dtype=np.int64)
    state[seg.state == STATE_AIMING] = 0
    state[seg.state == STATE_PAUSED_H] = 1
    ahead = np.r_[state[DEBOUNCE_SAMPLES:], np.full(min(DEBOUNCE_SAMPLES, n), state[-1])][:n]
    state[(state == 0) & (ahead == 1)] = 1
    hover_sm = np.linalg.norm(gaussian_smooth(clean, HOVER_SIGMA), axis=1)
    hover = [hover_sm[max(i0 - 18, 0):max(i0 - 3, 0)] for i0 in onsets if i0 >= 18 and seg.state[i0] == STATE_AIMING]
    return Labeled(
        seg.feat, (smooth / RATE_SCALE).astype(np.float32), gate, state, (raw / RATE_SCALE).astype(np.float32),
        onsets, np.concatenate(hover) if hover else np.zeros(0),
    )


def make_windows(items: list[Labeled], window: int, max_n: int, rng: np.random.Generator):
    """(X, omega, gate, state, raw) windows ending on labelled frames; recoil windows oversampled x3."""
    refs: list[tuple[int, int]] = []
    for si, it in enumerate(items):
        for i in range(window - 1, len(it.feat)):
            if it.state[i] >= 0:
                refs.append((si, i))
                if it.gate[i] > 0:
                    refs += [(si, i), (si, i)]
    if not refs:
        return None
    pick = rng.choice(len(refs), size=min(max_n, len(refs)), replace=False)
    X = np.empty((len(pick), window, items[0].feat.shape[1]), dtype=np.float32)
    om = np.empty((len(pick), 2), dtype=np.float32)
    gt = np.empty(len(pick), dtype=np.float32)
    st = np.empty(len(pick), dtype=np.int64)
    raw = np.empty((len(pick), 2), dtype=np.float32)
    for j, r in enumerate(pick):
        si, i = refs[r]
        it = items[si]
        X[j] = it.feat[i - window + 1:i + 1]
        om[j], gt[j], st[j], raw[j] = it.omega[i], it.gate[i], it.state[i], it.raw[i]
    return X, om, gt, st, raw


def split_holdout(segs: list[RealSegment], frac: float = 0.2) -> tuple[list[RealSegment], list[RealSegment]]:
    """Hold out the most recent ``frac`` of frames for an honest before/after comparison.

    ``segs`` arrive in recording order (files sorted by modification time, segments in time order).
    """
    total = sum(len(s.t) for s in segs)
    cut = int(total * (1.0 - frac))
    train: list[RealSegment] = []
    val: list[RealSegment] = []
    seen = 0
    for s in segs:
        n = len(s.t)
        if seen + n <= cut:
            train.append(s)
        elif seen >= cut:
            val.append(s)
        else:
            k = cut - seen
            if k >= MIN_SEGMENT:
                train.append(RealSegment(s.feat[:k], s.state[:k], s.t[:k], s.source))
            if n - k >= MIN_SEGMENT:
                val.append(RealSegment(s.feat[k:], s.state[k:], s.t[k:], s.source))
        seen += n
    return train, val


# ------------------------------------------------------------- metrics
@torch.no_grad()
def real_metrics(model: IMUIntentTCN, X, om, gt) -> dict[str, float]:
    model.eval()
    outs = [model(torch.from_numpy(X[i:i + 4096])) for i in range(0, len(X), 4096)]
    pred = torch.cat([o[0] for o in outs]).numpy()
    gate_p = torch.sigmoid(torch.cat([o[1] for o in outs])).squeeze(1).numpy()
    err = (pred - om) * RATE_SCALE
    recoil = gt > 0.5
    still = (np.linalg.norm(om, axis=1) * RATE_SCALE < 1.5) & ~recoil
    tp = float(((gate_p > 0.5) & recoil).sum())
    fp = float(((gate_p > 0.5) & ~recoil).sum())
    fn = float(((gate_p <= 0.5) & recoil).sum())
    m = {
        "omega_rmse_dps": float(np.sqrt((err ** 2).mean())),
        "recoil_rmse_dps": float(np.sqrt((err[recoil] ** 2).mean())) if recoil.any() else 0.0,
        "still_rms_dps": float(np.sqrt(((pred[still] * RATE_SCALE) ** 2).mean())) if still.any() else 0.0,
        "gate_f1": 2 * tp / max(2 * tp + fp + fn, 1.0),
        "windows": float(len(X)),
    }
    m["score"] = m["omega_rmse_dps"] + 0.5 * m["recoil_rmse_dps"] + 0.5 * m["still_rms_dps"]
    return m


def suggest_still_threshold(items: list[Labeled]) -> float | None:
    hover = np.concatenate([it.hover_speed for it in items]) if items else np.zeros(0)
    n_clicks = sum(len(it.onsets) for it in items)
    if n_clicks < 8 or len(hover) < 60:
        return None
    return float(np.clip(1.15 * np.percentile(hover, 80), 1.0, 4.0))


# ------------------------------------------------------------- training
@dataclass
class FinetuneReport:
    accepted: bool
    reason: str
    minutes: float = 0.0
    clicks: int = 0
    files: int = 0
    before: dict[str, float] = field(default_factory=dict)
    after: dict[str, float] = field(default_factory=dict)
    synth_before: dict[str, float] = field(default_factory=dict)
    synth_after: dict[str, float] = field(default_factory=dict)
    still_threshold_dps: float | None = None
    seconds: float = 0.0
    model_path: str | None = None
    finished: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def finetune(
    base_checkpoint: Path,
    files: list[Path],
    out_dir: Path = PERSONAL_DIR,
    *,
    steps: int = 400,
    min_minutes: float = 3.0,
    seed: int = 11,
    export_onnx: bool = True,
) -> FinetuneReport:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    segs = load_segments(files)
    items_all = [label_segment(s) for s in segs]
    frames = sum(int((it.state >= 0).sum()) for it in items_all)
    minutes = frames / NOMINAL_HZ / 60.0
    clicks = sum(len(it.onsets) for it in items_all)
    rep = FinetuneReport(False, "", minutes=minutes, clicks=clicks, files=len({s.source for s in segs}))
    rep.still_threshold_dps = suggest_still_threshold(items_all)
    if minutes < min_minutes:
        rep.reason = f"need {min_minutes - minutes:.1f} more minutes of aiming data"
        rep.seconds = time.perf_counter() - t0
        return rep

    base = load_tcn(base_checkpoint)
    window = base.cfg.window
    train_segs, val_segs = split_holdout(segs)
    tr = make_windows([label_segment(s) for s in train_segs], window, 40_000, rng)
    va = make_windows([label_segment(s) for s in val_segs], window, 12_000, rng)
    if tr is None or va is None:
        rep.reason = "not enough labelled windows yet"
        rep.seconds = time.perf_counter() - t0
        return rep
    synth_seqs = [synth_imu_sequence(rng, 20.0) for _ in range(30)]
    Xs, oms, gts, sts, _ = window_dataset(synth_seqs[6:], window, rng, 20_000)
    Xsv, omsv, gtsv, stsv, rawsv = window_dataset(synth_seqs[:6], window, rng, 3000)

    rep.before = real_metrics(base, va[0], va[1], va[2])
    rep.synth_before = evaluate_tcn(base, Xsv, omsv, gtsv, stsv, rawsv)

    model = copy.deepcopy(base)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    Xr, omr, gtr, str_ = (torch.from_numpy(a) for a in tr[:4])
    Xst, omst, gtst, stst = (torch.from_numpy(a) for a in (Xs, oms, gts, sts))
    state_w = torch.ones(base.cfg.n_states)
    half = 96
    for step in range(steps):
        model.train()
        for g in opt.param_groups:
            g["lr"] = _cosine(step, steps, 5e-4)
        ir = torch.randint(0, len(Xr), (half,))
        is_ = torch.randint(0, len(Xst), (half,))
        x = torch.cat([Xr[ir], Xst[is_]])
        x = x + torch.randn_like(x) * 0.003
        loss, _ = imu_loss(model(x), torch.cat([omr[ir], omst[is_]]), torch.cat([gtr[ir], gtst[is_]]),
                           torch.cat([str_[ir], stst[is_]]), state_w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    rep.after = real_metrics(model, va[0], va[1], va[2])
    rep.synth_after = evaluate_tcn(model, Xsv, omsv, gtsv, stsv, rawsv)
    rep.seconds = time.perf_counter() - t0

    better = rep.after["score"] < 0.98 * rep.before["score"]
    synth_ok = (rep.synth_after["omega_rmse_dps"] <= 1.25 * rep.synth_before["omega_rmse_dps"] + 0.2
                and rep.synth_after["gate_f1"] >= 0.8 * rep.synth_before["gate_f1"])
    if not better:
        rep.reason = "kept the current model: the new one was not better on your held-out data"
        return rep
    if not synth_ok:
        rep.reason = "kept the current model: the new one regressed on the safety checks"
        return rep

    history = out_dir / HISTORY_DIR.name
    out_dir.mkdir(parents=True, exist_ok=True)
    history.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tmp = out_dir / f"{TCN_FILE}.tmp"
    torch.save({"config": model.cfg.to_dict(), "state_dict": model.state_dict(), "metrics": rep.after,
                "personal": {"minutes": minutes, "clicks": clicks, "trained": stamp}}, tmp)
    final = out_dir / TCN_FILE
    onnx_final = final.with_suffix(".onnx")
    onnx_tmp: Path | None = None
    if export_onnx:
        try:
            onnx_tmp = export_tcn_onnx(tmp, out_dir / "imu_intent_tcn.onnx.tmp")
        except (ImportError, RuntimeError) as exc:
            log.warning("personal ONNX export skipped (%s); the torch runtime will be used", exc)
    tmp.replace(final)
    if onnx_tmp is not None:
        onnx_tmp.replace(onnx_final)
    else:
        onnx_final.unlink(missing_ok=True)  # never pair a new .pt with a stale .onnx
    shutil.copy2(final, history / f"imu_intent_tcn-{stamp}.pt")
    rep.accepted = True
    rep.model_path = str(final)
    gain = 100.0 * (1.0 - rep.after["score"] / max(rep.before["score"], 1e-9))
    rep.reason = f"new personal model: {gain:.0f}% better on your held-out data"
    return rep


def _lower_thread_priority() -> None:
    if sys.platform == "win32":
        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        k32.SetThreadPriority(k32.GetCurrentThread(), -1)  # THREAD_PRIORITY_BELOW_NORMAL


def _recorded_minutes(files: list[Path], since: float) -> float:
    frames = 0
    for p in files:
        if p.stat().st_mtime <= since:
            continue
        try:
            with np.load(p, allow_pickle=False) as d:
                if "state" in d.files:
                    st = d["state"]
                    frames += int(((st == STATE_AIMING) | (st == STATE_PAUSED_H)).sum())
        except (OSError, ValueError):
            continue
    return frames / NOMINAL_HZ / 60.0


class PersonalTrainer:
    """Runs fine-tuning in a low-priority background thread when enough new everyday data exists."""

    def __init__(
        self,
        baseline: Path,
        *,
        on_model: Callable[[Path], None],
        on_still_threshold: Callable[[float], None] | None = None,
        auto: bool = True,
        min_new_minutes: float = 10.0,
        files: Callable[[], list[Path]] = recording_files,
        out_dir: Path = PERSONAL_DIR,
    ) -> None:
        self.baseline = baseline
        self.on_model = on_model
        self.on_still_threshold = on_still_threshold
        self.auto = auto
        self.min_new_minutes = min_new_minutes
        self.files = files
        self.out_dir = out_dir
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.last: dict[str, Any] | None = self._read_status()

    @property
    def status_file(self) -> Path:
        return self.out_dir / STATUS_FILE.name

    def _read_status(self) -> dict[str, Any] | None:
        try:
            return json.loads(self.status_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def current_checkpoint(self) -> Path:
        p = self.out_dir / TCN_FILE
        return p if p.exists() else self.baseline

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def new_minutes(self) -> float:
        since = float((self.last or {}).get("finished", 0.0))
        return _recorded_minutes(self.files(), since)

    def status(self) -> dict[str, Any]:
        last = self.last or {}
        return {
            "running": self.running,
            "auto": self.auto,
            "active": (self.out_dir / TCN_FILE).exists(),
            "last_reason": last.get("reason"),
            "last_accepted": last.get("accepted"),
            "last_finished": last.get("finished"),
            "minutes_trained": last.get("minutes"),
            "before": last.get("before"),
            "after": last.get("after"),
            "still_threshold_dps": last.get("still_threshold_dps"),
            "min_new_minutes": self.min_new_minutes,
        }

    def notify_new_data(self, _path: Path | None = None) -> None:
        """Called after each everyday-recording chunk is saved (from the saver thread)."""
        if self.auto and not self.running and self.new_minutes() >= self.min_new_minutes:
            self.trigger()

    def trigger(self, force: bool = False) -> dict[str, Any]:
        with self._lock:
            if self.running:
                return {"ok": False, "error": "personal training is already running"}
            files = self.files()
            if not files:
                return {"ok": False, "error": "no recordings yet - just use WandPoint for a few minutes"}
            self._thread = threading.Thread(target=self._run, args=(files,), name="personal-train", daemon=True)
            self._thread.start()
            log.info("personal training started on %d recording file(s)%s", len(files), " (manual)" if force else "")
            return {"ok": True, "started": True}

    def _run(self, files: list[Path]) -> None:
        _lower_thread_priority()
        try:
            rep = finetune(self.current_checkpoint(), files, self.out_dir)
        except (RuntimeError, ValueError, OSError) as exc:
            log.exception("personal training failed")
            rep = FinetuneReport(False, f"training failed: {exc}")
        self.last = rep.to_dict()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.status_file.write_text(json.dumps(self.last, indent=2), encoding="utf-8")
        log.info("personal training: %s (%.0f s, %.1f min of data)", rep.reason, rep.seconds, rep.minutes)
        if rep.accepted and rep.model_path:
            self.on_model(Path(rep.model_path))
        if rep.still_threshold_dps is not None and self.on_still_threshold is not None:
            self.on_still_threshold(rep.still_threshold_dps)

    def revert(self) -> dict[str, Any]:
        with self._lock:
            if self.running:
                return {"ok": False, "error": "wait for the running training to finish"}
            pt = self.out_dir / TCN_FILE
            if not pt.exists():
                return {"ok": False, "error": "already using the baseline model"}
            history = self.out_dir / HISTORY_DIR.name
            history.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            shutil.move(str(pt), str(history / f"reverted-{stamp}.pt"))
            pt.with_suffix(".onnx").unlink(missing_ok=True)
            self.last = {**(self.last or {}), "reason": "reverted to the baseline model", "accepted": False,
                         "finished": time.time()}
            self.status_file.write_text(json.dumps(self.last, indent=2), encoding="utf-8")
        self.on_model(self.baseline)
        log.info("reverted to the baseline intent model")
        return {"ok": True}
