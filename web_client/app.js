/* WandPoint iPhone touch deck.
 * Streams DeviceMotion + DeviceOrientation and touch events to the PC over WSS
 * using the binary protocol defined in wandpoint/protocol.py (keep in sync).
 */
'use strict';

const MSG = { IMU: 0x01, BUTTON: 0x02, SCROLL: 0x03, PING: 0x04, PONG: 0x84 };
const FLAG = { LEFT: 1, RIGHT: 2, DRAG: 4, SCROLL: 8, ORI: 16 };
const BTN = { LEFT: 1, RIGHT: 2, DRAG: 3, RECENTER: 4 };
const ACT = { DOWN: 1, UP: 2, ON: 3, OFF: 4, PRESS: 5 };
const SPH = { BEGIN: 1, MOVE: 2, END: 3, MOMENTUM: 4, MOMENTUM_END: 5, CANCEL: 6 };

const MAX_BUFFERED = 2048;       // drop IMU frames rather than queue latency
const PING_MS = 500;
const MOMENTUM_TAU_MS = 325;     // iOS-like deceleration
const MOMENTUM_MIN_V = 0.02;     // px/ms
const FLICK_MIN_V = 0.12;        // px/ms needed to start momentum
const SCROLL_ACCEL = 0.55;       // velocity scaling: delta *= 1 + k*|v|

const $ = (id) => document.getElementById(id);
const S = {
  ws: null, seq: 0, flags: 0, connected: false, backoff: 250,
  ori: { a: 0, b: 0, g: 0, valid: false },
  rtt: 0, pingSeq: 0, imuCount: 0, imuHz: 0, lastHzT: performance.now(),
  dragLocked: false, audio: null, server: null, started: false,
};

// ------------------------------------------------------------------ encoders
function nextSeq() { S.seq = (S.seq + 1) & 0xffff; return S.seq; }

function sendBin(buf, droppable) {
  const ws = S.ws;
  if (!ws || ws.readyState !== WebSocket.OPEN) return false;
  if (droppable && ws.bufferedAmount > MAX_BUFFERED) return false;
  ws.send(buf);
  return true;
}

function sendImu(e) {
  const buf = new ArrayBuffer(64);
  const v = new DataView(buf);
  const a = e.acceleration || {}, g = e.accelerationIncludingGravity || {}, r = e.rotationRate || {};
  let interval = e.interval || 0;
  if (interval > 0 && interval < 1) interval *= 1000; // some Safari builds report seconds
  v.setUint8(0, MSG.IMU);
  v.setUint8(1, S.flags | (S.ori.valid ? FLAG.ORI : 0));
  v.setUint16(2, nextSeq(), true);
  v.setFloat64(4, performance.now(), true);
  const f = [a.x, a.y, a.z, g.x, g.y, g.z, r.alpha, r.beta, r.gamma, interval, S.ori.a, S.ori.b, S.ori.g];
  for (let i = 0; i < 13; i++) v.setFloat32(12 + 4 * i, Number.isFinite(f[i]) ? f[i] : 0, true);
  if (sendBin(buf, true)) S.imuCount++;
}

function sendButton(button, action) {
  const buf = new ArrayBuffer(14);
  const v = new DataView(buf);
  v.setUint8(0, MSG.BUTTON); v.setUint8(1, button); v.setUint8(2, action); v.setUint8(3, 0);
  v.setUint16(4, nextSeq(), true);
  v.setFloat64(6, performance.now(), true);
  sendBin(buf, false);
}

function sendScroll(phase, dx, dy) {
  const buf = new ArrayBuffer(20);
  const v = new DataView(buf);
  v.setUint8(0, MSG.SCROLL); v.setUint8(1, phase);
  v.setUint16(2, nextSeq(), true);
  v.setFloat64(4, performance.now(), true);
  v.setFloat32(12, dx, true); v.setFloat32(16, dy, true);
  sendBin(buf, false);
}

function sendPing() {
  const buf = new ArrayBuffer(16);
  const v = new DataView(buf);
  v.setUint8(0, MSG.PING); v.setUint8(1, 0);
  v.setUint16(2, (S.pingSeq = (S.pingSeq + 1) & 0xffff), true);
  v.setFloat64(4, performance.now(), true);
  v.setFloat32(12, S.rtt, true);
  sendBin(buf, false);
}

// --------------------------------------------------------------- connection
function connect() {
  const ws = new WebSocket(`wss://${location.host}/ws`);
  ws.binaryType = 'arraybuffer';
  S.ws = ws;
  ws.onopen = () => {
    S.connected = true; S.backoff = 250;
    ws.send(JSON.stringify({ type: 'hello', ua: navigator.userAgent, w: screen.width, h: screen.height, dpr: devicePixelRatio }));
    setConn();
  };
  ws.onmessage = (ev) => {
    if (typeof ev.data === 'string') { onStatus(JSON.parse(ev.data)); return; }
    const v = new DataView(ev.data);
    if (v.getUint8(0) === MSG.PONG) {
      const rtt = performance.now() - v.getFloat64(4, true);
      S.rtt = S.rtt ? S.rtt * 0.7 + rtt * 0.3 : rtt;
    }
  };
  ws.onclose = () => {
    S.connected = false; setConn();
    if (S.ws === ws) setTimeout(connect, S.backoff);
    S.backoff = Math.min(S.backoff * 2, 2000);
  };
  ws.onerror = () => ws.close();
}

function setConn() {
  const c = $('conn');
  c.textContent = S.connected ? 'LIVE' : 'OFFLINE';
  c.className = 'badge ' + (S.connected ? 'good' : 'bad');
}

function onStatus(msg) {
  if (msg.type !== 'status') return;
  S.server = msg;
  const mode = $('mode');
  mode.textContent = msg.state === 'AIMING' ? (msg.frozen ? 'HOLD' : 'AIMING') : msg.state.replace('_', ' ');
  mode.className = 'badge chip ' + (msg.state === 'AIMING' ? 'good' : 'warn');
  $('fusion').textContent = `fusion: ${msg.fusion || '--'}`;
  const paused = msg.state === 'PAUSED_HORIZONTAL' || msg.state === 'PAUSED_FLAT';
  $('pausebanner').classList.toggle('hidden', !paused);
  $('pausewhy').textContent = msg.state === 'PAUSED_FLAT' ? 'PHONE FLAT' : 'LANDSCAPE MODE';
  $('calibbanner').classList.toggle('hidden', !msg.calibrating);
  if (typeof msg.drag_locked === 'boolean' && msg.drag_locked !== S.dragLocked) setDragLock(msg.drag_locked, false);
}

setInterval(() => {
  const now = performance.now();
  S.imuHz = (S.imuCount * 1000) / (now - S.lastHzT);
  S.imuCount = 0; S.lastHzT = now;
  const hz = $('hz');
  hz.textContent = `${S.imuHz.toFixed(0)} Hz`;
  hz.className = 'badge ' + (S.imuHz > 50 ? 'good' : S.imuHz > 20 ? 'warn' : 'bad');
  const rtt = $('rtt');
  rtt.textContent = S.rtt ? `${S.rtt.toFixed(0)} ms` : '-- ms';
  rtt.className = 'badge ' + (!S.rtt ? '' : S.rtt < 25 ? 'good' : S.rtt < 60 ? 'warn' : 'bad');
}, 1000);
setInterval(sendPing, PING_MS);

// ------------------------------------------------------------------ sensors
function onOrientation(e) {
  if (e.alpha === null || e.beta === null) return;
  S.ori.a = e.alpha; S.ori.b = e.beta; S.ori.g = e.gamma; S.ori.valid = true;
}

let debugT = 0;
function onMotion(e) {
  sendImu(e);
  const now = performance.now();
  if (now - debugT > 200) {
    debugT = now;
    const b = S.ori.b * Math.PI / 180, g = S.ori.g * Math.PI / 180;
    const tilt = Math.asin(Math.min(1, Math.abs(Math.cos(b) * Math.sin(g)))) * 180 / Math.PI;
    $('debug').textContent = `β ${S.ori.b.toFixed(0)}° γ ${S.ori.g.toFixed(0)}° | landscape ${tilt.toFixed(0)}°`;
  }
}

async function start() {
  const err = $('starterr');
  err.textContent = '';
  try {
    if (!window.isSecureContext) throw new Error('Page is not a secure context. Trust the WandPoint CA first.');
    const needs = typeof DeviceMotionEvent !== 'undefined' && typeof DeviceMotionEvent.requestPermission === 'function';
    if (needs) {
      // Both prompts must be requested inside the same user gesture.
      const [m, o] = await Promise.all([
        DeviceMotionEvent.requestPermission(),
        DeviceOrientationEvent.requestPermission(),
      ]);
      if (m !== 'granted' || o !== 'granted') throw new Error('Motion & orientation access was denied. Reload and allow it.');
    }
    try {
      S.audio = new (window.AudioContext || window.webkitAudioContext)();
      await S.audio.resume();
    } catch (_) { S.audio = null; }
    window.addEventListener('deviceorientation', onOrientation, true);
    window.addEventListener('devicemotion', onMotion, true);
    requestWakeLock();
    $('start').classList.add('gone');
    S.started = true;
    connect();
  } catch (ex) {
    err.textContent = ex.message || String(ex);
  }
}

let wakeLock = null;
async function requestWakeLock() {
  try { if ('wakeLock' in navigator) wakeLock = await navigator.wakeLock.request('screen'); } catch (_) { wakeLock = null; }
}
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible' && S.started) requestWakeLock();
});

// ---------------------------------------------------------------- feedback
function tick(freq = 2200, dur = 0.018, gain = 0.05) {
  const ctx = S.audio;
  if (!ctx) return;
  const t = ctx.currentTime;
  const o = ctx.createOscillator();
  const g = ctx.createGain();
  o.type = 'triangle'; o.frequency.setValueAtTime(freq, t);
  g.gain.setValueAtTime(gain, t);
  g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  o.connect(g).connect(ctx.destination);
  o.start(t); o.stop(t + dur + 0.01);
}

function haptic() {
  // iOS 18+ produces a system haptic when a switch-style checkbox toggles.
  try { $('haptic').click(); } catch (_) { /* unsupported */ }
}

function feedback(freq) { tick(freq); haptic(); }

// ------------------------------------------------------------------ buttons
function bindPress(el, onDown, onUp) {
  const active = new Set();
  el.addEventListener('touchstart', (e) => {
    e.preventDefault();
    for (const t of e.changedTouches) active.add(t.identifier);
    if (active.size === e.changedTouches.length) { el.classList.add('pressed'); onDown(e); }
  }, { passive: false });
  const end = (e) => {
    e.preventDefault();
    for (const t of e.changedTouches) active.delete(t.identifier);
    if (active.size === 0 && el.classList.contains('pressed')) { el.classList.remove('pressed'); onUp(e); }
  };
  el.addEventListener('touchend', end, { passive: false });
  el.addEventListener('touchcancel', end, { passive: false });
}

function setFlag(bit, on) { S.flags = on ? (S.flags | bit) : (S.flags & ~bit); }

function setDragLock(on, notify) {
  S.dragLocked = on;
  setFlag(FLAG.DRAG, on);
  $('drag').classList.toggle('locked', on);
  $('draghint').textContent = on ? 'holding left' : 'off';
  if (notify) sendButton(BTN.DRAG, on ? ACT.ON : ACT.OFF);
}

bindPress($('left'), () => {
  cancelMomentum();
  if (S.dragLocked) { setDragLock(false, true); feedback(1600); return; }
  setFlag(FLAG.LEFT, true); sendButton(BTN.LEFT, ACT.DOWN); feedback(2400);
}, () => {
  if (S.flags & FLAG.LEFT) { setFlag(FLAG.LEFT, false); sendButton(BTN.LEFT, ACT.UP); }
});

bindPress($('right'), () => {
  cancelMomentum();
  setFlag(FLAG.RIGHT, true); sendButton(BTN.RIGHT, ACT.DOWN); feedback(1800);
}, () => { setFlag(FLAG.RIGHT, false); sendButton(BTN.RIGHT, ACT.UP); });

bindPress($('drag'), () => { setDragLock(!S.dragLocked, true); feedback(S.dragLocked ? 1300 : 1600); }, () => {});

bindPress($('recenter'), () => { sendButton(BTN.RECENTER, ACT.PRESS); feedback(3000); }, () => {});

// ------------------------------------------------------------------ layout
// "thumb": LEFT + tall scroll strip in the lower part of the screen (default).
// "classic": the original deck with the scroll pad on top. The choice is remembered on the phone.
const LAYOUT_KEY = 'wandpoint.layout';
function applyLayout(name) {
  const classic = name === 'classic';
  document.body.classList.toggle('classic', classic);
  $('layoutbtn').setAttribute('aria-label', classic ? 'Switch to thumb layout' : 'Switch to original layout');
}
function savedLayout() {
  try { return localStorage.getItem(LAYOUT_KEY) || 'thumb'; } catch (_) { return 'thumb'; }
}
applyLayout(savedLayout());
bindPress($('layoutbtn'), () => {
  const next = document.body.classList.contains('classic') ? 'thumb' : 'classic';
  try { localStorage.setItem(LAYOUT_KEY, next); } catch (_) { /* private browsing: not remembered */ }
  applyLayout(next);
  feedback(2000);
}, () => {});

// ------------------------------------------------------------- scroll pad
const pad = $('scrollpad');
const dot = $('scrolldot');
const SP = { id: null, x: 0, y: 0, accX: 0, accY: 0, samples: [], raf: 0, momentum: false, vx: 0, vy: 0, lastT: 0 };

function scaled(d, v) { return d * (1 + SCROLL_ACCEL * v); }

function flushScroll() {
  SP.raf = 0;
  if (SP.accX !== 0 || SP.accY !== 0) {
    sendScroll(SPH.MOVE, SP.accX, SP.accY);
    SP.accX = 0; SP.accY = 0;
  }
}

function cancelMomentum() {
  if (!SP.momentum) return;
  SP.momentum = false;
  sendScroll(SPH.MOMENTUM_END, 0, 0);
  setFlag(FLAG.SCROLL, false);
}

function momentumStep(t) {
  if (!SP.momentum) return;
  const dt = Math.min(t - SP.lastT, 50);
  SP.lastT = t;
  const decay = Math.exp(-dt / MOMENTUM_TAU_MS);
  SP.vx *= decay; SP.vy *= decay;
  const speed = Math.hypot(SP.vx, SP.vy);
  if (speed < MOMENTUM_MIN_V) { cancelMomentum(); return; }
  sendScroll(SPH.MOMENTUM, scaled(SP.vx * dt, speed), scaled(SP.vy * dt, speed));
  requestAnimationFrame(momentumStep);
}

pad.addEventListener('touchstart', (e) => {
  e.preventDefault();
  if (SP.id !== null) return;
  const was = SP.momentum;
  if (was) { SP.momentum = false; }
  const t = e.changedTouches[0];
  SP.id = t.identifier; SP.x = t.clientX; SP.y = t.clientY;
  SP.samples = [{ t: performance.now(), x: t.clientX, y: t.clientY }];
  setFlag(FLAG.SCROLL, true);
  sendScroll(SPH.BEGIN, 0, 0);
  pad.classList.add('pressed');
  const r = pad.getBoundingClientRect();
  dot.style.left = `${t.clientX - r.left}px`; dot.style.top = `${t.clientY - r.top}px`;
  dot.classList.add('on');
}, { passive: false });

pad.addEventListener('touchmove', (e) => {
  e.preventDefault();
  for (const t of e.changedTouches) {
    if (t.identifier !== SP.id) continue;
    const now = performance.now();
    const dx = t.clientX - SP.x, dy = t.clientY - SP.y;
    SP.x = t.clientX; SP.y = t.clientY;
    SP.samples.push({ t: now, x: t.clientX, y: t.clientY });
    while (SP.samples.length > 2 && now - SP.samples[0].t > 100) SP.samples.shift();
    const first = SP.samples[0];
    const span = Math.max(now - first.t, 1);
    const v = Math.hypot(t.clientX - first.x, t.clientY - first.y) / span;
    SP.accX += scaled(dx, v); SP.accY += scaled(dy, v);
    const r = pad.getBoundingClientRect();
    dot.style.left = `${t.clientX - r.left}px`; dot.style.top = `${t.clientY - r.top}px`;
    if (!SP.raf) SP.raf = requestAnimationFrame(flushScroll);
  }
}, { passive: false });

function padEnd(e, cancelled) {
  e.preventDefault();
  for (const t of e.changedTouches) {
    if (t.identifier !== SP.id) continue;
    SP.id = null;
    flushScroll();
    pad.classList.remove('pressed');
    dot.classList.remove('on');
    const now = performance.now();
    const first = SP.samples[0];
    const span = Math.max(now - first.t, 1);
    const vx = (t.clientX - first.x) / span, vy = (t.clientY - first.y) / span;
    if (cancelled) {
      sendScroll(SPH.CANCEL, 0, 0); setFlag(FLAG.SCROLL, false); return;
    }
    sendScroll(SPH.END, 0, 0);
    if (Math.hypot(vx, vy) >= FLICK_MIN_V && now - SP.samples[SP.samples.length - 1].t < 60) {
      SP.vx = vx; SP.vy = vy; SP.momentum = true; SP.lastT = now;
      requestAnimationFrame(momentumStep);
    } else {
      sendScroll(SPH.MOMENTUM_END, 0, 0);
      setFlag(FLAG.SCROLL, false);
    }
  }
}
pad.addEventListener('touchend', (e) => padEnd(e, false), { passive: false });
pad.addEventListener('touchcancel', (e) => padEnd(e, true), { passive: false });

// Block stray gestures (double-tap zoom, pinch, rubber-banding).
document.addEventListener('gesturestart', (e) => e.preventDefault());
document.addEventListener('dblclick', (e) => e.preventDefault());

$('startbtn').addEventListener('click', start);
