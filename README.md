# WandPoint

Turn an iPhone into a spatial air mouse for a Windows PC. Hold the phone upright like a wand, turn it
toward where you want to go, and the cursor follows. The screen is a touch deck laid out for the
thumb: LEFT and a tall scroll strip fill the lower part, with RIGHT, drag lock and recenter above them.

- **No app install.** The phone runs a web page in Safari and streams motion sensors over a local,
  TLS-secured WebSocket (60 Hz binary frames).
- **Steady by design.** Relative air-mouse pointing with a tremor filter, a stillness dead zone and
  pointer acceleration. A hand holding still gives a still cursor, and nothing drifts over time.
- **Learns your hand.** Small PyTorch models remove click recoil and sensor noise. They fine-tune
  themselves in the background on your everyday use, with no training session needed.
- **Optional webcam anchor (off by default).** At a desk the phone is out of the webcam's view, so
  the phone's own sensors do all the work. If you stand back from the screen in laser-pointer style,
  you can switch the webcam on (HUD Settings > Advanced, then restart). It tracks your hand and is
  used only when calibration shows it can see your hand well.
- **Ergonomic clutch.** Rotating the phone toward landscape pauses the cursor, with hysteresis and
  debounce. Laying it flat on the desk also pauses it. Scrolling freezes the cursor, and when you
  resume the cursor continues from where it stopped instead of jumping.
- **Desktop HUD.** Shows live traces from all three estimators, a per-stage latency breakdown,
  neural-net outputs, an ablation switch and a settings panel. The webcam view and its estimator
  appear only when the webcam is on.

```
 iPhone (Safari)                              Windows PC
 ┌──────────────┐   WSS 60 Hz binary    ┌───────────────────────────────────────────┐
 │ deviceorient │ ───────────────────▶  │ aiohttp server ─▶ Engine                  │
 │ devicemotion │   clicks / scroll /   │                     │  clutch state machine│
 │ touch deck   │   ping ◀── pong       │  webcam thread ─▶ tracker (skin+motion+   │
 └──────────────┘                       │                   face, phone-sliver vote)│
                                        │  IMUIntentTCN ─▶ ω̂, recoil gate, intent   │
                                        │  FusionPointerNet ─▶ parallax + drift     │
                                        │  One-Euro ─▶ SendInput (per-monitor DPI)  │
                                        │  HUD (http://127.0.0.1:8080/hud)          │
                                        └───────────────────────────────────────────┘
```

## Requirements

- Windows 10/11, Python 3.11+ (developed on 3.13)
- An iPhone on the same Wi-Fi network (iOS 16+; haptics need iOS 18)
- Optional: a USB webcam mounted top-center on the target monitor (off by default; only useful when
  standing back from the screen)

## Install

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev,onnx]"
```

`uv` works too (`uv venv` then `uv pip install -e ".[dev,onnx]"`). The `onnx` extra adds
onnxruntime, which makes inference about 10x faster than eager PyTorch on CPU and is used automatically
when it is installed.

Baseline checkpoints are in `checkpoints/`. To regenerate them from synthetic data (about 2 minutes on
a laptop CPU):

```powershell
.venv\Scripts\python -m wandpoint train
```

## First run

```powershell
.venv\Scripts\python -m wandpoint run
```

The console prints a QR code and the HUD opens in your browser.

1. **Trust the certificate (once).** Motion sensors need HTTPS. WandPoint makes its own local
   certificate authority in `.wandpoint/certs/`.
   - Scan the setup QR code (or open `http://<pc-ip>:8080/`) and tap **Download certificate**.
   - Install it in **Settings → General → VPN & Device Management**.
   - Turn it on in **Settings → General → About → Certificate Trust Settings**.
2. **Open the deck.** Scan the second QR code (`https://<pc-ip>:8443/`). Tap **Enable sensors &
   connect** and allow motion access.
3. **Turn on Portrait Orientation Lock** in Control Center so Safari doesn't rotate the page when you
   tilt the phone.
4. **Calibrate (once).** In the HUD click **Calibrate (9 points)**. Point the top edge of the phone at
   each pulsing target the way you normally hold it, **hold still**, and tap LEFT. A tap made while
   your hand is still moving is rejected, and the HUD asks you to hold steady. Press Esc to cancel.
   Calibration is saved to `.wandpoint/calibration.json`.
   - The result is graded in degrees of aim. Eyeballing a phone edge is good to about 2–4°.
   - You don't need to redo it after reconnecting. iPhone Safari restarts its compass heading on
     every page load, so WandPoint re-aligns the heading when the phone connects and keeps the
     calibrated pitch, which is measured against gravity.
   - The webcam is off by default and isn't needed.

Windows Firewall may ask about Python the first time. Allow it on **private** networks.

## Using it

| Gesture | Effect |
|---|---|
| Point the top edge at the screen | Moves the cursor |
| Tap **LEFT** / **RIGHT** | Click. Hold LEFT to drag |
| Double-tap **LEFT** | Double-click. The second tap is snapped onto the first so Windows always pairs them |
| **DRAG LOCK** | Holds left button down until tapped again |
| Drag on **SCROLL** | Scroll, natural direction. Flick for momentum. The cursor freezes while scrolling |
| Rotate toward landscape (≥ 55° for 150 ms) | Pause. Rotate back (≤ 35°) to resume from the same spot |
| Lay the phone flat and still | Pause. Click and scroll still work |
| ⌖ button | Recenter the cursor |
| Layout button (next to ⌖) | Switch the deck between the thumb layout (LEFT + tall scroll strip at the bottom) and the original one (scroll pad on top). Remembered on the phone |
| `Ctrl+Alt+W` on the PC | Turn cursor output on or off (safety switch) |

All thresholds can be changed in the HUD's settings panel and are saved to `.wandpoint/settings.json`.

### Pointing styles

- **Point (default).** The cursor goes where the phone points, but without the laser-pointer shake.
  - Holding still locks the cursor, and slow, careful moves are scaled down for fine control.
  - Every quick, decisive move pulls the cursor back to where the phone points, so the two never
    drift apart.
  - The pull strength is the HUD's **catch-up** setting.
  - If the cursor sits off to one side of where you point (the iOS heading drifts a little over
    time), point at the screen centre and tap ⌖.
- **Air mouse.** The cursor moves by how far and how fast you turn the phone, like a TV remote. It
  isn't tied to where you point.
  - **Tremor filter.** Hand tremor (8–12 Hz) is filtered out.
  - **Stillness dead zone.** Below a stillness threshold the cursor does not move at all. The HUD
    shows your hand speed against that threshold live.
  - **Acceleration.** Slow turns get a precision gain for small targets, and quick flicks get a boost
    to cross the 4K screen.
  - **Edge slip.** Pushing past a screen edge re-centres the mapping, so drift can never build up.
  - **Recenter.** The ⌖ button puts the cursor back in the middle.
- **Laser pointer.** The cursor sits exactly where the phone points. This needs calibration.
  - Every bit of hand sway shows on screen: about 80 px per degree on a 32" 4K monitor at arm's length.
  - iOS slowly loses its absolute heading, so it can drift over minutes. The webcam corrects that
    only if calibration showed it tracks your hand reliably.

### It learns from your everyday use

While you use WandPoint, it records compact sensor numbers to `.wandpoint/recordings/auto`, capped
at 300 MB with the oldest deleted first.
- **What is recorded:** the model's input features, button and scroll events, the cursor output and
  the tracked webcam anchor coordinates.
- **What is never recorded:** camera images.

After every 10 new minutes of use, a low-priority background job fine-tunes the intent model on those
recordings. The labels come from your own use:
- **Intended motion:** a zero-phase smoother over the whole recording.
- **Click recoil:** the moment of every click.
- **Landscape pauses:** what the clutch decided, in hindsight.

The new model replaces the current one only if it's measurably better on recent data that was held
out of training, and only if it passes synthetic safety checks. The HUD's **Your model** panel shows
the before and after numbers.
- **Revert:** **Revert to baseline**, or `python -m wandpoint models --revert`, goes back to the
  shipped model.
- **History:** every model is kept in `.wandpoint/models/history`.
- **Stillness threshold:** the same data measures how much your hand moves while you hover before a
  click. That sets the threshold unless you have moved the slider yourself.
- **Not recorded:** dry runs and the simulated phone are never recorded.
- **Older recordings:** recordings made before the iPhone gyro axis fix are skipped, because their
  features are scrambled.
### Ablation demo

The HUD draws all three estimators at the same time. The selected one drives the cursor.

- **FUSED_NN.** Gyro rates are cleaned by `IMUIntentTCN`, and click recoil is damped by its learned
  gate.
  - In absolute style, a complementary pull toward the iOS attitude estimate also limits drift.
  - In absolute style, once calibration shows the webcam can be trusted, `FusionPointerNet` adds a
    hand-position parallax term and a bounded, confidence-weighted drift observer.
- **IMU_ONLY.** Raw gyro, with no recoil gate. In absolute style you'll see it jump on every click and
  slowly drift.
- **WEBCAM_ONLY.** Hand position from the webcam alone: absolute but coarse, and limited to 30 fps.
  Only available when the webcam is on.

## Commands

| Command | Purpose |
|---|---|
| `python -m wandpoint run [--dry-run] [--no-vision] [--mode IMU_ONLY]` | Main app. `--dry-run` never moves the real cursor |
| `python -m wandpoint certs` | Create or refresh certificates and print the QR code |
| `python -m wandpoint train [--quick] [--no-onnx]` | Train baseline checkpoints on synthetic data |
| `python -m wandpoint finetune` | Fine-tune the intent model on your recorded use now (normally automatic) |
| `python -m wandpoint models [--revert]` | Show which intent model is in use, or go back to the baseline |
| `python -m wandpoint bench` | Inference and per-packet engine latency benchmarks |
| `python -m wandpoint monitors` / `cameras` | Show the detected hardware and what was selected |
| `python -m wandpoint camera-preview` | Webcam tracking window |
| `python -m wandpoint simulate-phone --seconds 20` | Stream a scripted fake phone into a running server |
| `python -m wandpoint replay .wandpoint/recordings/session-*.npz` | Replay a recorded session through the engine |

## Tests

```powershell
.venv\Scripts\python -m pytest                 # default: no real hardware
.venv\Scripts\python -m pytest -m hardware     # real SendInput + real webcam
```

## Notes and quirks

- **Webcam view.** DirectShow capture runs at 640x360 in YUY2 because the Brio 101 doesn't offer MJPG
  through DirectShow.
  - Larger modes drop to 5 fps.
  - 640x480 is a centre crop, about 25% narrower.
  - Tilt the camera down so it sees where your hand actually rests.
- **Webcam exposure.** Auto exposure in a dim room drops the camera to 4–15 fps, so WandPoint sets
  manual exposure (`vision.exposure = -5`, about 1/32 s) to get 30 fps. The camera **keeps** that
  setting after WandPoint exits. Set `vision.exposure` to `0` in `.wandpoint/settings.json` to switch back to auto exposure.
- **Elevated windows.** Windows blocks input injection into apps running as administrator (UIPI)
  unless WandPoint also runs elevated. The log warns when this happens.
- **MediaPipe (optional).** With `pip install -e ".[mediapipe]"` and a `hand_landmarker.task` model
  placed in `models/`, the tracker uses MediaPipe hand landmarks instead of the classic skin, motion
  and face tracker.
- **Monitor choice.** `auto` targets the physically largest monitor. You can change it from the HUD.

## License

MIT. See [LICENSE](LICENSE).
