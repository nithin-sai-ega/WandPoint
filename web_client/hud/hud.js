'use strict';
const $ = (id) => document.getElementById(id);
const COLORS = { FUSED_NN: '#4da3ff', IMU_ONLY: '#ff8a4d', WEBCAM_ONLY: '#b37dff' };
const TRAIL_S = 1.5;
let ws = null;
let snap = null;
const trails = { FUSED_NN: [], IMU_ONLY: [], WEBCAM_ONLY: [] };
const sparkHist = [];
let settingsKey = '';

function send(cmd) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(cmd)); }

function toast(text) {
  const t = $('toast'); t.textContent = text; t.classList.add('on');
  clearTimeout(toast.h); toast.h = setTimeout(() => t.classList.remove('on'), 2200);
}

function connect() {
  ws = new WebSocket(`ws://${location.host}/hud/ws`);
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === 'hello') { $('urls').innerHTML = `setup: ${m.setup_url}<br>deck: ${m.phone_url}`; }
    else if (m.type === 'snapshot') { snap = m; render(); }
    else if (m.type === 'reply') {
      if (!m.ok) toast(`${m.cmd}: ${m.error}`);
      else if (m.path) toast(`recording ${m.cmd === 'record' ? 'saved/started' : ''}: ${m.path}`);
    }
  };
  ws.onclose = () => setTimeout(connect, 1000);
}

function fmt(v, d = 1) { return v === null || v === undefined || Number.isNaN(v) ? '--' : Number(v).toFixed(d); }

function kv(el, pairs) {
  el.innerHTML = pairs.map(([k, v]) => `<span class="k">${k}</span><span>${v}</span>`).join('');
}

function bars(el, rows, max) {
  el.innerHTML = rows.map(([label, v, cls]) => {
    const pct = Math.max(0, Math.min(100, (v || 0) / max * 100));
    return `<div class="bar ${cls || ''}"><span>${label}</span><div class="track"><div class="fill" style="width:${pct}%"></div></div><span class="v">${fmt(v)} ms</span></div>`;
  }).join('');
}

function render() {
  const s = snap;
  const ph = $('phone');
  ph.textContent = s.phone_connected ? `phone live · ${fmt(s.rates.imu_hz, 0)} Hz` : 'phone offline';
  ph.className = 'chip ' + (s.phone_connected ? 'good' : 'bad');
  const st = $('state');
  st.textContent = s.state + (s.frozen ? ' (scroll hold)' : '') + (s.drag_locked ? ' · drag lock' : '');
  st.className = 'chip ' + (s.state === 'AIMING' ? 'good' : s.state === 'DISCONNECTED' ? 'bad' : 'warn');
  $('fusion').textContent = s.fusion;
  $('output').checked = s.output;
  document.querySelectorAll('#modes button').forEach((b) => b.classList.toggle('on', b.dataset.mode === s.mode));
  document.querySelectorAll('#styles button').forEach((b) => b.classList.toggle('on', b.dataset.style === s.style));
  renderMotion(s);
  renderPersonal(s.personal, s.auto_record);
  $('record').textContent = s.recording ? 'Stop recording' : 'Start recording';
  $('record').classList.toggle('rec', s.recording);
  $('calibrate').textContent = s.calibration ? `Calibrating ${s.calibration.index}/${s.calibration.total} (cancel)` : 'Calibrate (9 points)';

  const cam = !!(s.vision && s.vision.active);
  renderCamera(cam);
  const L = s.latency;
  bars($('lat'), [
    ['network (RTT/2)', L.net_oneway_ms],
    ['sensor sampling', L.sensor_half_interval_ms],
    ['pipeline mean', L.pipeline_ms.mean],
    ['pipeline p95', L.pipeline_ms.p95],
    ['TCN inference', L.infer_ms.mean],
    ['fusion net', L.fusion_ms.mean],
    ...(cam ? [['vision / frame', L.vision_ms]] : []),
    ['est. end-to-end', L.e2e_est_ms, 'total'],
  ], 40);
  sparkHist.push(L.e2e_est_ms); if (sparkHist.length > 180) sparkHist.shift();
  drawSpark();
  kv($('ratekv'), [
    ['IMU rate', `${fmt(s.rates.imu_hz, 0)} Hz`],
    ...(cam ? [['webcam', `${fmt(s.rates.vision_fps, 1)} fps`]] : []),
    ['RTT', `${fmt(L.rtt_ms)} ms`],
    ...(cam ? [['vision age', L.vision_age_ms === null ? '--' : `${fmt(L.vision_age_ms, 0)} ms`]] : []),
    ['packets / clicks', `${s.packets} / ${s.clicks}`],
  ]);

  const n = s.nn;
  const names = ['aiming', 'paused_horizontal', 'recenter_flick'];
  $('nn').innerHTML =
    `<div class="bar"><span>recoil gate</span><div class="track"><div class="fill" style="width:${(n.gate * 100).toFixed(0)}%;background:var(--warn)"></div></div><span class="v">${fmt(n.gate, 2)}</span></div>` +
    n.state_probs.map((p, i) => `<div class="bar"><span>${names[i]}</span><div class="track"><div class="fill" style="width:${(p * 100).toFixed(0)}%"></div></div><span class="v">${fmt(p, 2)}</span></div>`).join('') +
    `<div class="kv"><span class="k">model</span><span>${n.loaded ? 'TCN (' + n.runtime + ')' : 'not loaded'} · fusion ${n.fusion_loaded ? 'loaded' : 'off'}</span>` +
    `<span class="k">&omega;&#770; yaw/pitch</span><span>${n.omega_hat ? fmt(n.omega_hat[0]) + ' / ' + fmt(n.omega_hat[1]) + ' &deg;/s' : '--'}</span>` +
    `<span class="k">parallax / drift</span><span>${fmt(n.parallax[0], 3)}, ${fmt(n.parallax[1], 3)} / ${fmt(n.drift[0], 3)}, ${fmt(n.drift[1], 3)}</span></div>`;

  const v = s.vision;
  kv($('visionkv'), [
    ['backend', `${v.backend || '--'} · ${v.camera || '--'}`],
    ['hand', v.hand ? `(${fmt(v.hand.x, 2)}, ${fmt(v.hand.y, 2)}) s=${fmt(v.hand.s, 2)} conf ${fmt(v.hand.conf, 2)}` : 'not tracked'],
    ['face', v.face ? `(${fmt(v.face.x, 2)}, ${fmt(v.face.y, 2)}) conf ${fmt(v.face.conf, 2)}` : 'not tracked'],
    ['silhouette vote', `${fmt(v.horizontal_vote, 2)} (−1 vertical … +1 horizontal)`],
    ...(v.error ? [['error', v.error]] : []),
  ]);

  drawTilt(s.tilt);
  kv($('tiltkv'), [
    ['landscape angle', `${fmt(s.tilt.landscape_deg, 0)}° (pause ≥ ${fmt(s.tilt.engage_deg, 0)}°, resume ≤ ${fmt(s.tilt.release_deg, 0)}°)`],
    ['flat tilt', `${fmt(s.tilt.flat_deg, 0)}°`],
  ]);

  const rep = s.calibration_report;
  kv($('calkv'), rep && rep.ray_loo_err_uv !== undefined ? [
    ['calibration', `${s.calibrated ? 'active' : 'none'} · ${rep.points} pts · degree ${rep.ray_degree}`],
    ['aim match', `±${fmt(rep.ray_loo_err_uv * rep.h_span_deg, 1)}°  (≈${fmt(rep.ray_loo_err_uv * s.target_rect[2], 0)} px, cross-validated)`],
    ['spans', `${fmt(rep.h_span_deg, 1)}° × ${fmt(rep.v_span_deg, 1)}°  · aim spread ${fmt(rep.mean_spread_deg, 2)}°`],
  ] : [['calibration', s.calibrated ? 'active' : (s.style === 'relative'
    ? 'optional in air-mouse style (it only sets the turn-to-screen span)'
    : 'recommended: point at the 9 targets once so the cursor lands where you point')]]);
  if (rep && s.calibrated && s.style === 'absolute' && cam) {
    $('calkv').insertAdjacentHTML('beforeend', `<span class="k">webcam (optional)</span><span>${s.vision_trusted
      ? 'helping: it saw your hand clearly during calibration' : 'not used: it could not see your hand clearly, which is fine'}</span>`);
  }
  if (s.calibration && s.calibration.hint) $('calkv').insertAdjacentHTML('beforeend', `<span class="k">calibration</span><span class="hint">${s.calibration.hint}</span>`);

  const now = performance.now() / 1000;
  for (const [m, uv] of Object.entries(s.traces)) {
    if (m === 'WEBCAM_ONLY' && !cam) { trails[m].length = 0; continue; }
    trails[m].push([now, uv[0], uv[1]]);
    while (trails[m].length && now - trails[m][0][0] > TRAIL_S) trails[m].shift();
  }
  drawTraces(s.mode);
  const sk = JSON.stringify(s.settings);
  if (sk !== settingsKey && !$('settings').contains(document.activeElement)) { settingsKey = sk; buildSettings(s); }
  syncMonitors(s);
}

// Canvases are sized to their on-screen box times the display's pixel ratio every frame, so lines
// stay sharp at any window size or Windows scaling. All text lives in HTML, never in a canvas.
function fitCanvas(c) {
  const r = c.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  const g = c.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, r.width, r.height);
  return [g, r.width, r.height];
}

function drawTraces(active) {
  const [g, W, H] = fitCanvas($('traces'));
  const pad = 14;
  g.strokeStyle = '#2a3340'; g.lineWidth = 1.5;
  g.strokeRect(pad, pad, W - 2 * pad, H - 2 * pad);
  g.strokeStyle = '#161c25'; g.lineWidth = 1;
  for (let i = 1; i < 4; i++) {
    const x = pad + (W - 2 * pad) * i / 4, y = pad + (H - 2 * pad) * i / 4;
    g.beginPath(); g.moveTo(x, pad); g.lineTo(x, H - pad); g.stroke();
    g.beginPath(); g.moveTo(pad, y); g.lineTo(W - pad, y); g.stroke();
  }
  const toXY = ([, u, v]) => [
    pad + Math.min(Math.max(u, -0.05), 1.05) * (W - 2 * pad),
    pad + Math.min(Math.max(v, -0.05), 1.05) * (H - 2 * pad),
  ];
  g.lineCap = 'round'; g.lineJoin = 'round';
  for (const [m, pts] of Object.entries(trails)) {
    if (!pts.length) continue;
    const base = m === active ? 1 : 0.45;
    g.strokeStyle = COLORS[m]; g.lineWidth = m === active ? 2.5 : 1.5;
    smoothTrail(g, pts.map(toXY), base);
    const [x, y] = toXY(pts[pts.length - 1]);
    g.globalAlpha = base; g.fillStyle = COLORS[m];
    g.beginPath(); g.arc(x, y, m === active ? 7 : 4, 0, 7); g.fill();
  }
  g.globalAlpha = 1;
}

// The HUD gets ~15 samples a second, so joining them with straight lines looks like a polyline.
// Each piece is a quadratic curve from one midpoint to the next with the sample as the control point:
// the trail passes smoothly near every sample with no corners. Older pieces fade out like a tail.
function smoothTrail(g, xy, base) {
  const n = xy.length;
  if (n < 2) return;
  const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  for (let i = 1; i < n; i++) {
    const from = i === 1 ? xy[0] : mid(xy[i - 2], xy[i - 1]);
    const to = i === n - 1 ? xy[n - 1] : mid(xy[i - 1], xy[i]);
    g.globalAlpha = base * (0.15 + 0.85 * i / (n - 1));
    g.beginPath(); g.moveTo(from[0], from[1]);
    g.quadraticCurveTo(xy[i - 1][0], xy[i - 1][1], to[0], to[1]);
    g.stroke();
  }
}

function drawSpark() {
  const [g, W, H] = fitCanvas($('spark'));
  const max = Math.max(30, ...sparkHist);
  $('sparkmax').textContent = `scale 0–${max.toFixed(0)} ms`;
  g.strokeStyle = '#3ccf7a'; g.lineWidth = 1.5; g.lineJoin = 'round'; g.beginPath();
  sparkHist.forEach((v, i) => {
    const x = i / 179 * W, y = H - (v / max) * (H - 4) - 2;
    if (i) g.lineTo(x, y); else g.moveTo(x, y);
  });
  g.stroke();
}

function drawTilt(t) {
  const [g, W] = fitCanvas($('tilt'));
  const x = (deg) => 2 + (W - 4) * Math.min(deg, 90) / 90;
  g.fillStyle = '#1a2029'; g.fillRect(2, 8, W - 4, 14);
  g.fillStyle = 'rgba(240,180,41,.25)'; g.fillRect(x(t.engage_deg), 8, x(90) - x(t.engage_deg), 14);
  g.fillStyle = 'rgba(60,207,122,.2)'; g.fillRect(2, 8, x(t.release_deg) - 2, 14);
  g.fillStyle = '#e6e9ee'; g.fillRect(x(t.landscape_deg) - 1.5, 2, 3, 26);
}

// [section, key, label, min, max, step] grouped under headings; 'bool' rows are checkboxes.
const SETTINGS = [
  ['Pointing'],
  ['pointer', 'point_pull_deg', 'Catch-up after quick moves (°, point; lower = snappier)', 0.4, 6, 0.1],
  ['pointer', 'precision_gain', 'Slow-move precision gain', 0.1, 1, 0.05],
  ['pointer', 'still_threshold_dps', 'Hold-still threshold (°/s, auto-tuned)', 0.5, 5, 0.1],
  ['pointer', 'sensitivity', 'Sensitivity (air mouse)', 0.3, 3, 0.05],
  ['pointer', 'fast_gain', 'Fast-flick gain (air mouse)', 0.5, 3, 0.1],
  ['pointer', 'recoil_damping', 'Click-recoil damping', 0, 1, 0.02],
  ['Pause & scroll'],
  ['clutch', 'landscape_engage_deg', 'Pause at landscape angle (°)', 30, 85, 1],
  ['clutch', 'landscape_release_deg', 'Resume below angle (°)', 10, 70, 1],
  ['clutch', 'debounce_ms', 'Pause debounce (ms)', 0, 400, 10],
  ['clutch', 'flat_enabled', 'Pause when the phone lies flat and still', 'bool'],
  ['clutch', 'scroll_freezes_cursor', 'Freeze the cursor while scrolling', 'bool'],
  ['scroll', 'natural', 'Natural scrolling', 'bool'],
  ['scroll', 'wheel_units_per_px', 'Scroll speed', 0.5, 8, 0.1],
  ['Advanced'],
  ['pointer', 'one_euro_min_cutoff', 'One-Euro min cutoff (Hz, laser pointer)', 0.1, 5, 0.1],
  ['pointer', 'one_euro_beta', 'One-Euro speed beta (laser pointer)', 0, 40, 0.5],
  ['pointer', 'h_span_deg', 'Uncalibrated yaw span (°)', 10, 90, 1],
  ['pointer', 'v_span_deg', 'Uncalibrated pitch span (°)', 6, 60, 1],
  ['pointer', 'recenter_flick_enabled', 'Wrist-flick recenter gesture', 'bool'],
  ['vision', 'enabled', 'Use the webcam (optional; restart WandPoint after turning it on)', 'bool'],
];

function stepDecimals(step) { const s = String(step); return s.includes('.') ? s.split('.')[1].length : 0; }

// The webcam is optional and off by default: its card, estimator and stats only appear when a
// camera is actually running. The video stream is only requested while the card is shown.
let camShown = null;
function renderCamera(on) {
  if (on === camShown) return;
  camShown = on;
  $('camcard').classList.toggle('hidden', !on);
  $('video').src = on ? '/hud/video.mjpg' : '';
  document.querySelector('#modes [data-mode="WEBCAM_ONLY"]').classList.toggle('hidden', !on);
  $('modes').classList.toggle('no-cam', !on);
}

function renderMotion(s) {
  const m = s.motion;
  if (s.style === 'absolute') {
    $('motion').innerHTML = '<div class="note">Laser-pointer style: the One-Euro sliders and calibration control the feel.</div>';
    return;
  }
  const max = Math.max(m.still_threshold_dps * 4, 8);
  const pct = Math.min(m.speed_dps / max, 1) * 100;
  const th = m.still_threshold_dps / max * 100;
  const still = m.gain <= 0.001;
  $('motion').innerHTML =
    `<div class="bar"><span>hand speed</span><div class="track meter"><div class="fill" style="width:${pct.toFixed(0)}%;background:${still ? 'var(--good)' : 'var(--accent)'}"></div><div class="th" style="left:${th.toFixed(1)}%"></div></div><span class="v">${fmt(m.speed_dps)} °/s</span></div>` +
    `<div class="note">${still ? 'holding still: cursor locked' : `moving: gain ${fmt(m.gain, 2)}`} · yellow mark = still threshold ${fmt(m.still_threshold_dps, 2)} °/s</div>`;
}

function renderPersonal(p, rec) {
  const el = $('personal');
  if (!p) { el.innerHTML = '<div class="note">Personal training unavailable (no baseline checkpoint).</div>'; return; }
  const when = p.last_finished ? new Date(p.last_finished * 1000).toLocaleString() : 'never';
  const cmp = (k, d = 2) => p.before && p.after && p.before[k] !== undefined ? `${fmt(p.before[k], d)} → ${fmt(p.after[k], d)}` : '--';
  kv(el, [
    ['in use', p.active ? 'personal model (trained on your use)' : 'shipped baseline'],
    ['status', p.running ? 'training in the background…' : (p.last_reason || 'waiting for data')],
    ['last run', when],
    ['data', p.minutes_trained ? `${fmt(p.minutes_trained, 1)} min of aiming` : '--'],
    ['click jolt error', cmp('recoil_rmse_dps') + ' °/s'],
    ['hold-still error', cmp('still_rms_dps') + ' °/s'],
    ['recording', rec && rec.enabled ? `on (${Math.round(rec.frames / 60)} s in current chunk)` : 'off'],
    ['auto retrain', p.auto ? `after every ${fmt(p.min_new_minutes, 0)} new minutes` : 'off'],
  ]);
  $('retrain').disabled = p.running;
}

function buildSettings(s) {
  const el = $('settings');
  el.innerHTML = '';
  for (const [sec, key, label, min, max, step] of SETTINGS) {
    if (key === undefined) {
      const h = document.createElement('h3'); h.textContent = sec; el.appendChild(h);
      continue;
    }
    const row = document.createElement('label');
    const val = s.settings[sec][key];
    if (min === 'bool') {
      row.className = 'row check';
      row.innerHTML = `<span>${label}</span><input type="checkbox" ${val ? 'checked' : ''}>`;
      row.querySelector('input').onchange = (e) => send({ cmd: 'set_setting', section: sec, key, value: e.target.checked });
    } else {
      const d = stepDecimals(step);
      row.className = 'row slider';
      row.innerHTML = `<span>${label}</span><b class="val">${Number(val).toFixed(d)}</b>` +
        `<input type="range" min="${min}" max="${max}" step="${step}" value="${val}">`;
      const b = row.querySelector('b');
      const inp = row.querySelector('input');
      inp.oninput = () => { b.textContent = Number(inp.value).toFixed(d); };
      inp.onchange = () => send({ cmd: 'set_setting', section: sec, key, value: Number(inp.value) });
    }
    el.appendChild(row);
  }
}

let monitorsKey = '';
function syncMonitors(s) {
  const key = JSON.stringify(s.monitors) + s.target_monitor;
  if (key === monitorsKey) return;
  monitorsKey = key;
  const sel = $('monitor');
  const opts = [['auto', 'auto (largest)'], ['primary', 'primary'], ['all', 'all monitors']]
    .concat(s.monitors.map((m) => [m.device, m.desc]));
  sel.innerHTML = opts.map(([v, l]) => `<option value="${v}" ${v === s.target_monitor ? 'selected' : ''}>${l}</option>`).join('');
}

$('monitor').onchange = (e) => send({ cmd: 'set_target_monitor', device: e.target.value });
document.querySelectorAll('#modes button').forEach((b) => { b.onclick = () => send({ cmd: 'set_mode', mode: b.dataset.mode }); });
$('recenter').onclick = () => send({ cmd: 'recenter' });
$('calibrate').onclick = () => send({ cmd: snap && snap.calibration ? 'cancel_calibration' : 'start_calibration' });
$('clearcal').onclick = () => { if (confirm('Discard the current calibration?')) send({ cmd: 'clear_calibration' }); };
$('record').onclick = () => send({ cmd: 'record', on: !(snap && snap.recording) });
$('output').onchange = (e) => send({ cmd: 'set_output', on: e.target.checked });
document.querySelectorAll('#styles button').forEach((b) => { b.onclick = () => send({ cmd: 'set_setting', section: 'pointer', key: 'style', value: b.dataset.style }); });
$('retrain').onclick = () => send({ cmd: 'finetune_now' });
$('revert').onclick = () => { if (confirm('Go back to the shipped baseline model? (Your trained models stay in .wandpoint/models/history.)')) send({ cmd: 'revert_personal' }); };
connect();
