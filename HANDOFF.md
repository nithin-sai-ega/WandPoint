# WandPoint — handoff

Living status document. Last updated: 2026-12-17 (Milestones 1–7 complete; feedback from the
third real-phone test addressed in Milestone 8).

## Status by milestone

| # | Milestone | State | Verified by |
|---|---|---|---|
| 1 | Protocol, TLS/CA + QR, aiohttp HTTPS/WSS server, iPhone deck, clutch | done | `test_protocol`, `test_server` (real TLS round trip), `test_clutch` |
| 2 | Geometry, One-Euro, pointer channels, DPI-aware SendInput, multi-monitor, engine | done | `test_geometry_filters`, `test_desktop`, `test_engine` |
| 3 | Threaded webcam tracker (hand x,y,s,conf + face + phone-sliver vote), HUD overlay | done | `test_vision`; real Brio 101 at 30 fps / 6–10 ms per frame |
| 4 | `IMUIntentTCN`, `FusionPointerNet`, synthetic data, training, ONNX export, runtimes | done | `test_ml`, `checkpoints/metrics.json`, `wandpoint bench` |
| 5 | 9-point calibration wizard (Tk overlay), ridge/LOO fit, fusion fine-tune, recorder | done | `test_calibration` (live flow through the engine) |
| 6 | Full HUD (traces, latency, NN, clutch, settings, ablation), end-to-end integration | done | `test_integration` (phone sim over WSS + synthetic camera + NN), HUD checked in a browser |
| 7 | Fixes from the first real iPhone test: relative pointing, webcam trust gate, steadier calibration, wider camera view, everyday recording + personal fine-tuning | done | `test_motion`, `test_personal`, updated `test_calibration`; HUD checked in a browser; real Brio at 640x360 / 30 fps |
| 8 | Third real-phone test: double-tap = double-click, thumb-reach deck layout, quick moves land with the phone | done | `test_motion` (double-click, landing), replay of the 15:14 recording, deck checked at 440x956 in a browser |

Test suite: **102 passed**, 2 deselected (`hardware` marker: real SendInput, real webcam; both pass).

## What the first real test showed (and what changed)

Taken from the 11:21 run log and `.wandpoint/calibration.json`:

- **Jitter while holding still.** Absolute pointing at the calibrated 48° span is about 80 px per
  degree on the 4K screen, so normal hand sway appears directly as cursor jitter.
  - Fix: the **relative style** is now the default (`wandpoint/motion.py`). It has a speed-adaptive
    tremor filter, a two-stage stillness dead zone, pointer acceleration and edge slip.
  - Simulated tremor (9 Hz 0.12° + slow 0.25° sway + noise): < 3 px total range, against > 30 px in
    absolute style.
- **Gets weird after a couple of minutes.** The webcam reported a confident "hand" (0.55–0.75) almost
  all the time, even with the hand out of view. Its calibration fit was useless (LOO error 0.52 of
  the screen). The fusion net's drift observer kept integrating that wrong anchor.
  - Fix: the webcam is used only when calibration proves it predicts the cursor (≥ 6 points seen,
    LOO error ≤ 0.15). The drift correction is clamped to ±0.08 of the screen.
  - Relative style doesn't use an absolute anchor at all, so it can't drift.
- **The second calibration was rushed.** About 1 s per point, with up to 3° of movement per tap. It
  replaced a better one (≈ 500 px vs 220 px error).
  - Fix: taps with more than 1.2° of hand movement are rejected and the HUD asks the user to hold
    still. Samples now use the median, and the result message grades the fit (good / fair / poor).
- **Small camera view.** 640x480 was a centre crop of the 16:9 sensor.
  - Fix: 640x360 gives the full width at 30 fps. Settings migration v2 updates saved configs.
  - Larger modes are 5 fps over DirectShow YUY2.
- **Synthetic-only models.**
  - **Everyday recording:** `ml.auto_record`, numbers only, no images, 5-minute chunks, 300 MB cap.
    Writes are atomic.
  - **Background fine-tuning:** `wandpoint/ml/personal.py`. It self-labels intended rate with a
    zero-phase smoother, recoil from click timestamps, and landscape intent from clutch hindsight.
  - **Accept rule:** a new model is kept only if it's better on held-out recent data and passes
    synthetic safety checks. Revert is available, and history is kept.
  - **Stillness threshold:** auto-tuned from the user's own hover speed before clicks.
  - **Result:** for a simulated user with a 19 Hz / 3.5° thumb jolt, held-out recoil error dropped
    from 20.2 to 2.2 °/s, and the absolute-style click kick from 5.5 to 1.3 px. Training took about
    9 s on CPU.
  - Dry runs and the simulated phone are never recorded.

## Second real-phone test (12:26 run): why it felt worse, and the fixes

- **The gyro axes were scrambled on iPhone.** WebKit reports `rotationRate` alpha/beta/gamma about
  device x/y/z. The W3C spec, and the code, assumed z/x/y.
  - Measured agreement with the orientation stream: 0.98/0.97 under the WebKit order, −0.21/0.06
    under the spec order.
  - Every gyro-driven cursor move on the real phone was wrong. Absolute style hid much of it because
    it is pulled toward iOS attitude.
  - Fix: `GyroAxisCheck` in `geometry.py`. It takes a user-agent prior, then decides from the data
    within about 2–3 s of movement. Recordings now store canonical `rot` and a `gyro_conv` column.
  - Personal training skips files without that column.
- **Relative style lost the phone-to-cursor link.** In the log, the cursor sat a median 1700 px from
  where the phone pointed. Your grip is a pointer grip, not a TV-remote grip.
  - Fix: the new default **point** style (`RelativePointer` with `pull_deg`). It locks when still,
    uses the precision gain on slow moves, and pulls toward the calibrated pointing direction in
    proportion to quick turning.
  - Replaying the real recording, the cursor-to-phone gap after calibration dropped from 1623 to
    166 px median (p90 3982 → 571).
  - Motion while the hand is nearly still is 8 px/s, against 147 px/s in laser-pointer style.
- **The iOS heading restarts on every page load.** Calibration centre yaw was 17° at 11:21 and 2° at
  12:26, while pitch matched.
  - In point style, `PointerChannel.anchor_yaw` re-solves only the yaw reference on each connect.
- **The calibration message read like an error.** "poor - try again, slower" plus "webcam assist off"
  appeared even for very steady taps (0.14° spread).
  - It is now graded in degrees of aim (≤ 3.5° good, ≤ 6° OK).
  - The webcam is mentioned only when it is actually helping, in laser-pointer style.
- Settings v3 migrates the old `relative` default to `point`.

## Third real-phone test (15:14 run): stable, three refinements

Point style was stable when held still. Feedback: the scroll pad was out of thumb reach on the
6.9" phone, double-click was unreliable, and quick moves felt slightly short or laggy.

- **Double-click.** Windows pairs two clicks only within about 4 px (`SM_CXDOUBLECLK`), and each tap
  nudges the cursor further than that on a 4K screen.
  - A second left tap within the Windows double-click time and within 2% of the screen width of
    the first is now moved exactly onto the first. The cursor is held there while the finger is down.
  - The hold is released after 0.25 s, so a double-click-drag still works.
  - There's no new button: double-tap LEFT.
- **Deck layout.** From top to bottom:
  - the status bar with recenter;
  - DRAG LOCK and RIGHT side by side;
  - LEFT and a tall SCROLL strip on the right side, filling the lower part of the screen where a
    right thumb rests.
  - A layout button in the status bar switches back to the original deck (`body.classic`, saved
    in the phone's `localStorage`).
  - The first try on the phone showed a scrambled deck. Safari had paired the new page with a cached
    old `style.css`. The phone page and HUD now link assets as `?v=<mtime>`, and static files are
    served `no-cache`.
- **Quick moves landed short.** Replaying the 15:14 recording:
  - The point-style gain only reached 1:1 at 90°/s, and the catch-up pull was 2.5°.
  - Moves at 15–40°/s were scaled down, and the pull faded out before closing the gap.
  - Fix: 1:1 by 30°/s (`POINT_FULL_GAIN_DPS`) and a 1.2° pull. Settings v4 migrates the old 2.5
    default.

  | Replay | Old | New |
  |---|---|---|
  | Gap 100 ms after a fast move | 79 px | 38 px |
  | Cursor/phone lag | 17 ms | 0 ms |
  | Cursor-to-phone gap, median | 130 px | 84 px |
  | Motion while holding still | 10.7 px/s | 10.6 px/s |

  The slow-move precision test (a 4° glide moves well under 1:1) still passes.

## Webcam off by default (settings v5)

Point style ran on phone sensors alone in every real session. The webcam never passed the
calibration trust gate (camera LOO error 0.41–0.55 against the 0.15 limit), because at a desk the
phone and hand sit below its view. Its only remaining effect was the sideways-phone vote, which moved
the landscape-pause angle by up to ±6° from mostly noise. It also cost a 30 fps CPU thread.

- `vision.enabled` now defaults to `false`, and migration v5 flips the old saved default. With it
  off, the app doesn't open the camera.
- The HUD hides the webcam card, the `WEBCAM_ONLY` estimator and the vision latency/rate rows unless
  a camera is running (`vision.active` in the snapshot).
- **Settings > Advanced > Use the webcam** turns it back on after a restart. Turning it off applies at
  once, and if `WEBCAM_ONLY` was selected the engine falls back to `FUSED_NN`.
- No retraining was needed. The intent TCN, and the personal fine-tunes of it, take only IMU and
  click features, and recordings never held camera data. `FusionPointerNet` was only ever applied
  with a trusted webcam in laser-pointer style.
- The camera code is still in place. Removing it entirely is a possible later step if it isn't
  missed: `wandpoint/vision`, the fusion net's camera inputs, `WEBCAM_ONLY`, and the OpenCV and
  MediaPipe dependencies.

## Key numbers (this laptop: Core Ultra 7 155H, CPU only)

Baseline checkpoints (`checkpoints/metrics.json`, synthetic hold-out):

- TCN angular-rate RMSE 1.25 °/s vs 5.34 °/s raw gyro
- Recoil-window RMSE 0.72 °/s vs 10.16 °/s raw
- Recoil gate F1 0.99; intent state accuracy 0.996
- Fusion pointer error (uv) 0.094 with vision vs 0.167 IMU-only; 0.156 vs 0.167 without vision

Inference latency (`python -m wandpoint bench`):

| Step | Mean |
|---|---|
| TCN, onnxruntime | 0.08 ms |
| TCN, eager torch | 0.9 ms |
| Fusion net, onnxruntime | 0.02 ms |
| Engine per IMU packet, onnxruntime | 0.27 ms |

Live HUD with the simulated phone: RTT about 1–2 ms on loopback. Estimated end-to-end latency is
about 10 ms, mostly the 60 Hz sensor half-interval.

## Commands

```powershell
.venv\Scripts\python -m pip install -e ".[dev,onnx]"   # env (venv built with Python 3.13)
.venv\Scripts\python -m wandpoint run                   # app; HUD at http://127.0.0.1:8080/hud
.venv\Scripts\python -m wandpoint run --dry-run         # no real cursor movement
.venv\Scripts\python -m wandpoint train                 # full baseline (~2 min); --quick for ~20 s
.venv\Scripts\python -m wandpoint finetune              # personal fine-tune now (normally automatic)
.venv\Scripts\python -m wandpoint models [--revert]      # which intent model is in use / back to baseline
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
  - `recordings/session-*.npz` (manual) and `recordings/auto/auto-*.npz` (everyday, capped)
  - `models/imu_intent_tcn.{pt,onnx}` (personal model, preferred over the baseline when present),
    `models/personal.json` (last training report), `models/history/`
  - `logs/` (JSON-lines)
- Ports: 8443 HTTPS/WSS (phone), 8080 HTTP (setup page, CA download, QR; `/hud` loopback-only)

## Hardware facts and quirks

- **Monitors.**
  - DISPLAY2 is the LG 4K, 3840x2160 at 150%, 697x392 mm. It's the primary, at origin (0,0), and
    the auto target.
  - DISPLAY1 is the laptop panel, 1920x1200 at 125%, at (3840, 960).
- **Brio 101.**
  - DirectShow offers YUY2 only. 640x360 and 640x480 run at 30 fps; 864x480 and up run at 5 fps.
    640x360 is the full sensor width, and 640x480 is a centre crop.
  - The camera currently looks above desk height. Tilting it down would let it see a resting hand.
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
- `pointer.style`:
  - `relative` (default) integrates the cleaned angular rate through `RelativePointer`.
  - `absolute` uses the calibrated ray mapping, plus optional fusion.
  - All traces run in both styles so the HUD can compare them. The style switch re-anchors, so the
    cursor doesn't jump.
- Saved settings hold every value, so changed defaults need a migration in `config.migrate_settings`
  (bump `SETTINGS_VERSION`).
- FusionPointerNet is applied only when a calibration profile exists. Parallax is multiplied by vision
  confidence inside the model, so the output degrades to IMU-only when there's no hand in view.

## Not done yet / next steps

1. Fourth real-phone test: double-tap LEFT in Explorer, reach of the new deck layout, and whether
   quick moves now land with the phone. If quick moves feel too jumpy, raise **catch-up** in the
   HUD (1.2 → 2.5 restores the old feel). A left-handed mirror of the deck isn't built yet.
2. Known, left as is for now (owner's call): during a very fast swing the cursor sometimes freezes
   or skips, then jumps to where the hand stops. It's acceptable as is. Not investigated yet.
   Candidates to check against a recording with fast swings:
   - the phone dropping IMU frames when the socket buffer passes `MAX_BUFFERED` (app.js);
   - iOS gyro or attitude saturating;
   - the recoil gate firing on the swing;
   - the point-style pull snapping to the target as the swing ends.
3. After 10+ minutes of normal use, check the HUD's **Your model** panel. The first personal
   fine-tune should run on its own; `wandpoint finetune` forces it.
4. The `FusionPointerNet` is still trained only on synthetic data and is only used in absolute style
   with a trusted webcam. Fine-tuning it on real data would need calibration taps and clicks as
   absolute targets.
5. A stronger hand detector would make the webcam useful at desk height, for example the MediaPipe
   model in `models/`. So would a camera tilted down.
6. Git: Milestones 1–8 and the deck follow-ups are on `origin/main`. Commit and push only with the owner's go-ahead.
