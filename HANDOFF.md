# WandPoint — handoff

Living status document. Last updated: 2026-12-17 (Milestones 1–6 complete).

## Status by milestone

| # | Milestone | State | Verified by |
|---|---|---|---|
| 1 | Protocol, TLS/CA + QR, aiohttp HTTPS/WSS server, iPhone deck, clutch | done | `test_protocol`, `test_server` (real TLS round trip), `test_clutch` |
| 2 | Geometry, One-Euro, pointer channels, DPI-aware SendInput, multi-monitor, engine | done | `test_geometry_filters`, `test_desktop`, `test_engine` |
| 3 | Threaded webcam tracker (hand x,y,s,conf + face + phone-sliver vote), HUD overlay | done | `test_vision`; real Brio 101 at 30 fps / 6–10 ms per frame |
| 4 | `IMUIntentTCN`, `FusionPointerNet`, synthetic data, training, ONNX export, runtimes | done | `test_ml`, `checkpoints/metrics.json`, `wandpoint bench` |
| 5 | 9-point calibration wizard (Tk overlay), ridge/LOO fit, fusion fine-tune, recorder | done | `test_calibration` (live flow through the engine) |
| 6 | Full HUD (traces, latency, NN, clutch, settings, ablation), end-to-end integration | done | `test_integration` (phone sim over WSS + synthetic camera + NN), HUD checked in a browser |

Test suite: **70 passed**, 2 deselected (`hardware` marker: real SendInput, real webcam).

## Key numbers (this laptop: Core Ultra 7 155H, CPU only)

Baseline checkpoints (`checkpoints/metrics.json`, synthetic hold-out):

- TCN angular-rate RMSE 1.25 °/s vs 5.34 °/s raw gyro
- Recoil-window RMSE 0.72 °/s vs 10.16 °/s raw
- Recoil gate F1 0.99; intent state accuracy 0.996
- Fusion pointer error (uv) 0.094 with vision vs 0.167 IMU-only; 0.156 vs 0.167 without vision

Inference latency (`python -m wandpoint bench`):

| Step | Mean |
|---|---|
| TCN, onnxruntime | 0.14 ms |
| TCN, eager torch | 1.8 ms |
| Fusion net, onnxruntime | 0.04 ms |
| Engine per IMU packet, onnxruntime | 0.20 ms |

Live HUD with the simulated phone: RTT about 1–2 ms on loopback. Estimated end-to-end latency is
about 10 ms, mostly the 60 Hz sensor half-interval.

## Commands

```powershell
.venv\Scripts\python -m pip install -e ".[dev,onnx]"   # env (venv built with Python 3.13)
.venv\Scripts\python -m wandpoint run                   # app; HUD at http://127.0.0.1:8080/hud
.venv\Scripts\python -m wandpoint run --dry-run         # no real cursor movement
.venv\Scripts\python -m wandpoint train                 # full baseline (~2 min); --quick for ~20 s
.venv\Scripts\python -m wandpoint bench
.venv\Scripts\python -m wandpoint simulate-phone --seconds 20   # with `run` already going
.venv\Scripts\python -m pytest                          # add `-m hardware` for real devices
```

## Files and paths

- Checkpoints (committed): `checkpoints/imu_intent_tcn.{pt,onnx}`, `checkpoints/fusion_pointer.{pt,onnx}`,
  `checkpoints/metrics.json`
- Local state (gitignored), all under `.wandpoint/`:
  - `certs/` (CA + leaf cert/key)
  - `settings.json`
  - `calibration.json`
  - `fusion_adapted.pt` (per-user fine-tune made during calibration)
  - `recordings/session-*.npz`
  - `logs/` (JSON-lines)
- Ports: 8443 HTTPS/WSS (phone), 8080 HTTP (setup page, CA download, QR; `/hud` loopback-only)

## Hardware facts and quirks

- **Monitors.**
  - DISPLAY2 is the LG 4K, 3840x2160 at 150%, 697x392 mm. It's the primary, at origin (0,0), and
    the auto target.
  - DISPLAY1 is the laptop panel, 1920x1200 at 125%, at (3840, 960).
- **Brio 101.**
  - DirectShow offers YUY2 only, so capture is 640x480.
  - Auto exposure in a dim room gives 4–15 fps; manual exposure −5 gives 30 fps. The camera keeps
    manual exposure after exit.
  - The MSMF backend hung during probing. Use DirectShow.
- **COM.** Camera enumeration (pygrabber) must run on the main thread. `CameraThread.start()` resolves
  the device before it spawns the worker.
- **Python packages.**
  - torch 2.16 CPU wheels have no `torch.jit`, so export uses the ONNX dynamo exporter (onnxscript).
  - MediaPipe 1.4 has no `mp.solutions` and no bundled hand model. It's optional, and used only if
    `models/hand_landmarker.task` exists.
- **Console.** Windows consoles default to cp1252. The CLI reconfigures stdout to UTF-8 for the
  block-character QR code.
- **Tracker.**
  - Neutral gray and white fall inside a loose skin model, so the skin prior is tight and gray is
    excluded.
  - A wooden door in view is rejected by the motion-history gate and the full-height-blob rule.
- **iOS.**
  - Motion permission must be requested inside the button tap.
  - Portrait Orientation Lock should be on.
  - The CA must be enabled in Certificate Trust Settings, not just installed.

## Design decisions worth knowing

- Ray = device +y axis from W3C Euler angles: yaw = α, pitch = β, roll γ about the ray. Landscape angle =
  asin(|cosβ·sinγ|), flat tilt = acos(|cosβ·cosγ|). Both are sign-agnostic, so left- and right-hand
  rotations behave the same.
- Clutch: engage 55° after 150 ms, release 35°. The webcam phone-sliver vote shifts engage by up to
  ±6°. Flat pause needs ≤ 10° tilt, still for 600 ms.
- Every resume (unpause, scroll end, mode switch, output toggle) re-anchors all pointer channels to
  the current cursor, so the cursor never jumps.
- If no TCN is loaded, a heuristic recoil gate (70 ms hold + 50 ms fade after each tap) keeps
  FUSED_NN usable.
- FusionPointerNet is applied only when a calibration profile exists. Parallax is multiplied by vision
  confidence inside the model, so the output degrades to IMU-only when there's no hand in view.

## Not done yet / next steps

1. Live test on the real iPhone 17 Pro Max:
   - Confirm the sign check (`SignCheck` in `engine.py`) and the default spans feel right.
   - Then run calibration and tune the One-Euro min-cutoff and beta from the HUD.
2. Record a few real sessions (HUD → Start recording) and fine-tune the TCN on them. `replay` already
   streams `.npz` sessions through the engine. A training path from real recordings isn't written
   yet; currently training is synthetic only.
3. Optionally download `hand_landmarker.task` into `models/` and compare the trackers in the HUD.
4. Git:
   - Remote `origin` → `github.com/nithin-sai-ega/WandPoint` (public, empty).
   - No commits yet; commit and push happen only with the owner's go-ahead.
