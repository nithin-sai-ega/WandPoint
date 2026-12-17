# WandPoint

Turn an iPhone into a spatial air mouse for a Windows PC. Hold the phone upright like a wand, point it
at the monitor, and the cursor follows. The bottom of the screen is a touch deck: left and right click,
drag lock, a scroll pad with momentum, and recenter.

- **No app install.** The phone runs a web page in Safari and streams motion sensors over a local,
  TLS-secured WebSocket (60 Hz binary frames).
- **Visual-inertial fusion.** A webcam on top of the monitor tracks your hand and face and gives a
  coarse spatial anchor. Small PyTorch models remove click recoil and gyro drift.
- **Ergonomic clutch.** Rotating the phone toward landscape pauses the cursor, with hysteresis and
  debounce. Laying it flat on the desk also pauses it. Scrolling freezes the cursor, and when you
  resume the cursor continues from where it stopped instead of jumping.
- **Desktop HUD.** Shows live traces from all three estimators, a per-stage latency breakdown,
  neural-net outputs, the webcam overlay with tracking boxes, an ablation switch and a settings panel.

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
- A USB webcam mounted top-center on the target monitor (optional, but needed for fusion)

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
4. **Calibrate.** In the HUD click **Calibrate (9 points)**. Point the top edge of the phone at each
   pulsing target and tap the deck. Press Esc to cancel. The fit takes a couple of seconds and is
   saved to `.wandpoint/calibration.json`. Without calibration the pointer still works, but in
   relative mode with default spans.

Windows Firewall may ask about Python the first time. Allow it on **private** networks.

## Using it

| Gesture | Effect |
|---|---|
| Point the top edge at the screen | Moves the cursor |
| Tap **LEFT** / **RIGHT** | Click. Hold LEFT to drag |
| **DRAG LOCK** | Holds left button down until tapped again |
| Drag on **SCROLL** | Scroll, natural direction. Flick for momentum. The cursor freezes while scrolling |
| Rotate toward landscape (≥ 55° for 150 ms) | Pause. Rotate back (≤ 35°) to resume from the same spot |
| Lay the phone flat and still | Pause. Click and scroll still work |
| ⌖ button | Recenter the cursor |
| `Ctrl+Alt+W` on the PC | Turn cursor output on or off (safety switch) |

All thresholds can be changed in the HUD's settings panel and are saved to `.wandpoint/settings.json`.

### Ablation demo

The HUD draws all three estimators at the same time. The selected one drives the cursor.

- **FUSED_NN.** Gyro rates are cleaned by `IMUIntentTCN`: click recoil is damped by the learned
  gate, and a complementary pull toward the iOS attitude estimate removes drift. After calibration,
  `FusionPointerNet` adds a hand-position parallax term and a confidence-weighted drift observer
  anchored to the webcam.
- **IMU_ONLY.** Raw integrated gyro. You'll see it jump on every click and slowly drift.
- **WEBCAM_ONLY.** Hand position from the webcam alone: absolute but coarse, and limited to 30 fps.

## Commands

| Command | Purpose |
|---|---|
| `python -m wandpoint run [--dry-run] [--no-vision] [--mode IMU_ONLY]` | Main app. `--dry-run` never moves the real cursor |
| `python -m wandpoint certs` | Create or refresh certificates and print the QR code |
| `python -m wandpoint train [--quick] [--no-onnx]` | Train baseline checkpoints on synthetic data |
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

- **Webcam exposure.** DirectShow capture runs at 640x480 in YUY2 because the Brio 101 doesn't offer
  MJPG through DirectShow. Auto exposure in a dim room drops the camera to 4–15 fps, so WandPoint sets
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
