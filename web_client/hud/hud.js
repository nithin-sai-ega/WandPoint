'use strict';
const $ = (id) => document.getElementById(id);
const COLORS = { FUSED_NN: '#4da3ff', IMU_ONLY: '#ff8a4d', WEBCAM_ONLY: '#b37dff' };
const TRAIL_S = 1.5;
let ws = null;
let snap = null;
const trails = { FUSED_NN: [], IMU_ONLY: [], WEBCAM_ONLY: [] };
const sparkHist = [];
let settingsBuilt = false;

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
  $('record').textContent = s.recording ? 'Stop recording' : 'Start recording';
  $('record').classList.toggle('rec', s.recording);
  $('calibrate').textContent = s.calibration ? `Calibrating ${s.calibration.index}/${s.calibration.total} (cancel)` : 'Calibrate (9 points)';

  const L = s.latency;
  bars($('lat'), [
    ['network (RTT/2)', L.net_oneway_ms],
    ['sensor sampling', L.sensor_half_interval_ms],
    ['pipeline mean', L.pipeline_ms.mean],
    ['pipeline p95', L.pipeline_ms.p95],
    ['TCN inference', L.infer_ms.mean],
    ['fusion net', L.fusion_ms.mean],
    ['vision / frame', L.vision_ms],
    ['est. end-to-end', L.e2e_est_ms, 'total'],
  ], 40);
  sparkHist.push(L.e2e_est_ms); if (sparkHist.length > 180) sparkHist.shift();
  drawSpark();
  kv($('ratekv'), [
    ['IMU rate', `${fmt(s.rates.imu_hz, 0)} Hz`], ['webcam', `${fmt(s.rates.vision_fps, 1)} fps`],
    ['RTT', `${fmt(L.rtt_ms)} ms`], ['vision age', L.vision_age_ms === null ? '--' : `${fmt(L.vision_age_ms, 0)} ms`],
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
    ['cross-validated error', `${fmt(rep.ray_loo_err_uv * s.target_rect[2], 0)} px  (fit ${fmt(rep.ray_fit_err_uv * s.target_rect[2], 0)} px)`],
    ['spans', `${fmt(rep.h_span_deg, 1)}° × ${fmt(rep.v_span_deg, 1)}°  · aim spread ${fmt(rep.mean_spread_deg, 2)}°`],
  ] : [['calibration', s.calibrated ? 'active' : 'not calibrated — press Calibrate with the phone connected']]);

  const now = performance.now() / 1000;
  for (const [m, uv] of Object.entries(s.traces)) {
    trails[m].push([now, uv[0], uv[1]]);
    while (trails[m].length && now - trails[m][0][0] > TRAIL_S) trails[m].shift();
  }
  drawTraces(s.mode);
  if (!settingsBuilt) buildSettings(s);
  syncMonitors(s);
}

function drawTraces(active) {
  const c = $('traces'); const g = c.getContext('2d');
  const W = c.width, H = c.height, pad = 24;
  g.clearRect(0, 0, W, H);
  g.strokeStyle = '#2a3340'; g.lineWidth = 2;
  g.strokeRect(pad, pad, W - 2 * pad, H - 2 * pad);
  g.strokeStyle = '#161c25'; g.lineWidth = 1;
  for (let i = 1; i < 4; i++) {
    const x = pad + (W - 2 * pad) * i / 4, y = pad + (H - 2 * pad) * i / 4;
    g.beginPath(); g.moveTo(x, pad); g.lineTo(x, H - pad); g.stroke();
    g.beginPath(); g.moveTo(pad, y); g.lineTo(W - pad, y); g.stroke();
  }
  for (const [m, pts] of Object.entries(trails)) {
    if (!pts.length) continue;
    g.strokeStyle = COLORS[m]; g.globalAlpha = m === active ? 1 : 0.45; g.lineWidth = m === active ? 2.5 : 1.5;
    g.beginPath();
    pts.forEach(([, u, v], i) => {
      const x = pad + Math.min(Math.max(u, -0.05), 1.05) * (W - 2 * pad);
      const y = pad + Math.min(Math.max(v, -0.05), 1.05) * (H - 2 * pad);
      if (i) g.lineTo(x, y); else g.moveTo(x, y);
    });
    g.stroke();
    const [, u, v] = pts[pts.length - 1];
    g.fillStyle = COLORS[m];
    g.beginPath(); g.arc(pad + u * (W - 2 * pad), pad + v * (H - 2 * pad), m === active ? 7 : 4, 0, 7); g.fill();
  }
  g.globalAlpha = 1;
}

function drawSpark() {
  const c = $('spark'); const g = c.getContext('2d');
  g.clearRect(0, 0, c.width, c.height);
  const max = Math.max(30, ...sparkHist);
  g.strokeStyle = '#3ccf7a'; g.lineWidth = 1.5; g.beginPath();
  sparkHist.forEach((v, i) => {
    const x = i / 179 * c.width, y = c.height - (v / max) * (c.height - 4) - 2;
    if (i) g.lineTo(x, y); else g.moveTo(x, y);
  });
  g.stroke();
  g.fillStyle = '#808a98'; g.font = '11px Segoe UI';
  g.fillText(`e2e est. (max ${max.toFixed(0)} ms)`, 4, 12);
}

function drawTilt(t) {
  const c = $('tilt'); const g = c.getContext('2d');
  const W = c.width, H = c.height;
  g.clearRect(0, 0, W, H);
  const x = (deg) => 6 + (W - 12) * Math.min(deg, 90) / 90;
  g.fillStyle = '#1a2029'; g.fillRect(6, 18, W - 12, 14);
  g.fillStyle = 'rgba(240,180,41,.25)'; g.fillRect(x(t.engage_deg), 18, x(90) - x(t.engage_deg), 14);
  g.fillStyle = 'rgba(60,207,122,.2)'; g.fillRect(6, 18, x(t.release_deg) - 6, 14);
  g.fillStyle = '#e6e9ee'; g.fillRect(x(t.landscape_deg) - 2, 12, 4, 26);
  g.fillStyle = '#808a98'; g.font = '11px Segoe UI';
  g.fillText('0° portrait', 6, 50); g.fillText('90° landscape', W - 80, 50);
}

const SETTINGS = [
  ['clutch', 'landscape_engage_deg', 'pause at landscape angle (°)', 30, 85, 1],
  ['clutch', 'landscape_release_deg', 'resume below angle (°)', 10, 70, 1],
  ['clutch', 'debounce_ms', 'pause debounce (ms)', 0, 400, 10],
  ['clutch', 'flat_enabled', 'pause when phone lies flat & still', 'bool'],
  ['clutch', 'scroll_freezes_cursor', 'freeze cursor while scrolling', 'bool'],
  ['pointer', 'one_euro_min_cutoff', 'One-Euro min cutoff (Hz)', 0.1, 5, 0.1],
  ['pointer', 'one_euro_beta', 'One-Euro speed beta', 0, 40, 0.5],
  ['pointer', 'recoil_damping', 'recoil damping', 0, 1, 0.02],
  ['pointer', 'h_span_deg', 'uncalibrated yaw span (°)', 10, 90, 1],
  ['pointer', 'v_span_deg', 'uncalibrated pitch span (°)', 6, 60, 1],
  ['pointer', 'recenter_flick_enabled', 'wrist-flick recenter gesture', 'bool'],
  ['scroll', 'natural', 'natural scrolling', 'bool'],
  ['scroll', 'wheel_units_per_px', 'scroll speed', 0.5, 8, 0.1],
];

function buildSettings(s) {
  settingsBuilt = true;
  const el = $('settings');
  el.innerHTML = '';
  for (const [sec, key, label, min, max, step] of SETTINGS) {
    const row = document.createElement('label'); row.className = 'row';
    const val = s.settings[sec][key];
    if (min === 'bool') {
      row.innerHTML = `<span>${label}</span><input type="checkbox" ${val ? 'checked' : ''}>`;
      row.querySelector('input').onchange = (e) => send({ cmd: 'set_setting', section: sec, key, value: e.target.checked });
    } else {
      row.innerHTML = `<span>${label} <b class="mono">${val}</b></span><input type="range" min="${min}" max="${max}" step="${step}" value="${val}">`;
      const b = row.querySelector('b');
      const inp = row.querySelector('input');
      inp.oninput = () => { b.textContent = inp.value; };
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
connect();
