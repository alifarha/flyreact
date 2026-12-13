// FlyReact viewer: draws every neuron of the simulated fly brain and plays back its spikes.
import { Live } from './live.js';
// No dependencies, no build step. Data comes from pipeline/export_viewer.py (see viewer/data/).

const GROUPS = ['opticL', 'opticR', 'mushroom', 'central', 'lateral', 'giant', 'descending', 'other'];
const LABEL = {
  opticL: 'Optic lobe, left', opticR: 'Optic lobe, right', descending: 'Descending neurons',
  giant: 'Giant fiber (escape)', central: 'Central complex', mushroom: 'Mushroom body', lateral: 'Lateral horn',
};
const COLOR = {
  opticL: [0.30, 0.80, 0.95], opticR: [0.38, 0.62, 1.00], mushroom: [0.72, 0.55, 1.00], central: [0.45, 0.93, 0.62],
  lateral: [1.00, 0.84, 0.42], giant: [1.00, 0.30, 0.43], descending: [1.00, 0.63, 0.15], other: [0.60, 0.67, 0.78],
};
const REGION_ROWS = ['opticL', 'opticR', 'descending', 'giant', 'central', 'mushroom', 'lateral'];
const css = (c) => `rgb(${c.map((v) => Math.round(v * 255)).join(',')})`;
const $ = (id) => document.getElementById(id);

// ---------- state ----------
const S = {
  n: 0, act: null, clips: [], docs: {}, spikes: {}, clip: null,
  t: 0, prevT: -1, playing: true, speed: 1,
  yaw: 0, pitch: 0.12, dist: 3.05, sway: 0, rotate: true, dragging: false,
  showDriven: 0, gfSmooth: 0, escapeUntil: 0, inputScale: { motion: 1, loom: 1 },
  slowEscapes: true, eff: 1, base: null, eye: {}, eyeFrame: -1, sound: false, live: null, liveObj: null, group: null, shapes: null, showShapes: true,
};

// ---------- WebGL ----------
const canvas = $('gl');
const gl = canvas.getContext('webgl2', { antialias: false, alpha: false });
if (!gl) { $('loading').textContent = 'This viewer needs WebGL 2. Please try a current browser.'; throw new Error('no webgl2'); }

const VS = `#version 300 es
in vec3 aPos; in float aGroup; in float aDriven; in float aAct;
uniform mat4 uMVP; uniform float uPx; uniform vec3 uColors[9]; uniform float uShowDriven;
out vec3 vCol;
void main() {
  vec4 p = uMVP * vec4(aPos, 1.0);
  gl_Position = p;
  int g = int(aGroup + 0.5);
  float a = clamp(aAct, 0.0, 1.0);
  float giant = g == 5 ? 1.0 : 0.0;
  float size = 0.0075 * (1.0 + 0.9 * a) + giant * (0.02 + 0.07 * a);
  gl_PointSize = g == 8 ? 0.0 : max(1.5, uPx * size / p.w);
  vec3 base = uColors[g];
  vec3 rest = mix(vec3(0.42, 0.50, 0.66), base, 0.45) * 0.07;        // faint "ghost" brain at rest
  rest += uShowDriven * aDriven * vec3(0.55, 0.50, 0.30);            // optional: mark the neurons we drive
  vec3 hot = mix(base, vec3(1.0), a * a * 0.12) * a * (0.9 + 2.0 * giant);
  vCol = rest + hot;
}`;
const FS = `#version 300 es
precision mediump float;
in vec3 vCol; out vec4 o;
void main() {
  float d = length(gl_PointCoord - 0.5) * 2.0;
  float f = smoothstep(1.0, 0.0, d);
  o = vec4(vCol * f * f, 1.0);
}`;

function shader(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
const prog = gl.createProgram();
gl.attachShader(prog, shader(gl.VERTEX_SHADER, VS));
gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, FS));
gl.linkProgram(prog);
if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
gl.useProgram(prog);
const vao = gl.createVertexArray();
gl.bindVertexArray(vao);

// Second pass: neurons are summed into a half-float image, then mapped to the screen so that dense, busy
// regions keep their colour instead of clipping to white.
const post = gl.createProgram();
gl.attachShader(post, shader(gl.VERTEX_SHADER, `#version 300 es
void main() { gl_Position = vec4(vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2.0 - 1.0, 0.0, 1.0); }`));
gl.attachShader(post, shader(gl.FRAGMENT_SHADER, `#version 300 es
precision highp float;
uniform sampler2D uTex; out vec4 o;
void main() {
  vec3 c = texelFetch(uTex, ivec2(gl_FragCoord.xy), 0).rgb;
  float l = max(c.r, max(c.g, c.b));
  float v = min(1.0, log2(1.0 + l * 9.0) / 5.6);           // log curve: structure stays visible in busy regions
  vec3 m = l > 1e-5 ? c / l * v : vec3(0.0);
  m = mix(m, vec3(1.0), smoothstep(0.75, 1.0, v) * 0.45);
  o = vec4(m + vec3(0.016, 0.024, 0.039), 1.0);
}`));
gl.linkProgram(post);
const hdr = !!gl.getExtension('EXT_color_buffer_float');

// Third program: traced shapes (skeletons) of the escape-pathway neurons, drawn as lines. Each line vertex
// carries the slot of its neuron; brightness and type are looked up in a small texture updated every frame.
const lineProg = gl.createProgram();
gl.attachShader(lineProg, shader(gl.VERTEX_SHADER, `#version 300 es
in vec3 aPos; in float aSlot; in float aDist;
uniform mat4 uMVP; uniform sampler2D uAct; uniform vec3 uCol[3];
uniform float uPulse;      // escape pulse: position along the giant fiber (0 = cell body end, 1 = far tip), < 0 = off
uniform vec2 uOffset;      // screen offset, to draw the giant fiber a few pixels thick
uniform float uGain;
out vec3 vCol;
void main() {
  gl_Position = uMVP * vec4(aPos, 1.0);
  gl_Position.xy += uOffset * gl_Position.w;
  vec2 a = texelFetch(uAct, ivec2(int(aSlot + 0.5), 0), 0).rg;
  int type = int(a.g * 255.0 + 0.5);
  vCol = uCol[type] * (0.03 + 1.1 * a.r) * uGain;
  if (type == 0 && uPulse >= 0.0) {
    float d = (aDist - uPulse) / 0.07;
    vCol += vec3(1.0, 0.62, 0.55) * exp(-d * d) * 3.0 * uGain;       // illustration of the spike running down the axon
  }
}`));
gl.attachShader(lineProg, shader(gl.FRAGMENT_SHADER, `#version 300 es
precision mediump float;
in vec3 vCol; out vec4 o;
void main() { o = vec4(vCol, 1.0); }`));
gl.linkProgram(lineProg);
const lineVao = gl.createVertexArray(), actTex = gl.createTexture();
const SHAPE_COLOR = [[1.0, 0.30, 0.43], [1.0, 0.78, 0.30], [0.95, 0.45, 0.95]];   // giant fiber, LPLC2, LC4
const emptyVao = gl.createVertexArray();
const fbo = gl.createFramebuffer(), fboTex = gl.createTexture();

const U = Object.fromEntries(['uMVP', 'uPx', 'uColors', 'uShowDriven'].map((n) => [n, gl.getUniformLocation(prog, n)]));
let actBuf = null;

function attrib(name, data, size) {
  const b = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, b);
  gl.bufferData(gl.ARRAY_BUFFER, data, name === 'aAct' ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, name);
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
  return b;
}

// column-major 4x4 helpers
function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
}
function lookAt(e) { // camera at e, looking at the origin, y up
  const l = Math.hypot(e[0], e[1], e[2]);
  const z = [e[0] / l, e[1] / l, e[2] / l];
  let x = [z[2], 0, -z[0]]; const xl = Math.hypot(x[0], x[2]); x = [x[0] / xl, 0, x[2] / xl];
  const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
  const d = (a) => -(a[0] * e[0] + a[1] * e[1] + a[2] * e[2]);
  return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, d(x), d(y), d(z), 1];
}
function mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  }
  return o;
}

const FOV = 35 * Math.PI / 180;
function resize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width === w && canvas.height === h) return;
  canvas.width = w; canvas.height = h;
  gl.viewport(0, 0, w, h);
  if (!hdr) return;
  gl.bindTexture(gl.TEXTURE_2D, fboTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, fboTex, 0);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
}

function draw() {
  resize();
  const aspect = canvas.width / canvas.height;
  const dist = Math.max(S.dist, 3.5 / aspect) * (1 - 0.07 * FX.kick);   // keep the whole brain in view; brief push-in on an escape
  const yaw = S.yaw + (S.rotate ? 0.5 * Math.sin(S.sway * 0.22) : 0);
  const eye = [dist * Math.sin(yaw) * Math.cos(S.pitch), dist * Math.sin(S.pitch), dist * Math.cos(yaw) * Math.cos(S.pitch)];
  gl.useProgram(prog);
  gl.bindVertexArray(vao);
  const mvp = mul(perspective(FOV, aspect, 0.1, 50), lookAt(eye));
  const lift = aspect < 0.8 ? (S.live ? 0.46 : 0.16) : 0;     // tall phone screens: move the brain up, clear of the bottom panels
  if (lift) { mvp[1] += lift * mvp[3]; mvp[5] += lift * mvp[7]; mvp[9] += lift * mvp[11]; mvp[13] += lift * mvp[15]; }
  gl.uniformMatrix4fv(U.uMVP, false, mvp);
  FX.mvp = mvp;
  gl.uniform1f(U.uPx, canvas.height / (2 * Math.tan(FOV / 2)));
  gl.uniform1f(U.uShowDriven, S.showDriven);
  gl.bindBuffer(gl.ARRAY_BUFFER, actBuf);
  gl.bufferSubData(gl.ARRAY_BUFFER, 0, S.act);
  gl.enable(gl.BLEND);
  if (hdr) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.clearColor(0, 0, 0, 1);
  } else {                                                 // fallback without float render targets
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_COLOR);
    gl.clearColor(0.016, 0.024, 0.039, 1);
  }
  gl.clear(gl.COLOR_BUFFER_BIT);
  gl.drawArrays(gl.POINTS, 0, S.n);
  drawShapes(mvp);
  if (!hdr) return;
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.disable(gl.BLEND);
  gl.useProgram(post);
  gl.bindVertexArray(emptyVao);
  gl.bindTexture(gl.TEXTURE_2D, fboTex);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

function drawShapes(mvp) {
  const sh = S.shapes;
  if (!sh || !S.showShapes) return;
  for (let k = 0; k < sh.n; k++) sh.tex[k * 2] = Math.min(255, S.act[sh.model[k]] * 255);
  gl.useProgram(lineProg);
  gl.bindVertexArray(lineVao);
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, actTex);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, sh.n, 1, gl.RG, gl.UNSIGNED_BYTE, sh.tex);
  gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, 'uMVP'), false, mvp);
  gl.uniform1i(gl.getUniformLocation(lineProg, 'uAct'), 1);
  gl.uniform3fv(gl.getUniformLocation(lineProg, 'uCol'), SHAPE_COLOR.flat());
  const uOff = gl.getUniformLocation(lineProg, 'uOffset'), uGain = gl.getUniformLocation(lineProg, 'uGain');
  gl.uniform1f(gl.getUniformLocation(lineProg, 'uPulse'), FX.pulse);
  gl.uniform2f(uOff, 0, 0); gl.uniform1f(uGain, 1);
  gl.drawArrays(gl.LINES, 0, sh.nVerts);
  if (sh.nGiant) {                                         // giant fiber again, offset by a pixel each way: a thicker line
    const px = 1.3 * 2 / canvas.width, py = 1.3 * 2 / canvas.height;
    gl.uniform1f(uGain, 0.6);
    for (const [ox, oy] of [[px, 0], [-px, 0], [0, py], [0, -py]]) { gl.uniform2f(uOff, ox, oy); gl.drawArrays(gl.LINES, 0, sh.nGiant); }
  }
  gl.activeTexture(gl.TEXTURE0);
}

async function loadShapes() {
  const meta = await fetch('data/shapes.json', { cache: 'no-cache' }).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  if (!meta) return;
  const buf = await fetch('data/shapes.bin', { cache: 'no-cache' }).then((r) => r.arrayBuffer());
  const nV = meta.nVerts, p16 = new Uint16Array(buf, 0, nV * 3), s16 = new Uint16Array(buf, nV * 6, nV);
  const d16 = buf.byteLength >= nV * 10 ? new Uint16Array(buf, nV * 8, nV) : new Uint16Array(nV);
  const pos = new Float32Array(nV * 3);
  for (let i = 0; i < nV * 3; i++) pos[i] = p16[i] / 65535 * 2 - 1;
  gl.useProgram(lineProg);
  gl.bindVertexArray(lineVao);
  for (const [name, data, size] of [['aPos', pos, 3], ['aSlot', Float32Array.from(s16), 1], ['aDist', Float32Array.from(d16, (x) => x / 65535), 1]]) {
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(lineProg, name);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
  }
  const n = meta.neurons.length, tex = new Uint8Array(n * 2);
  meta.neurons.forEach((m, k) => { tex[k * 2 + 1] = m.type; });
  gl.bindTexture(gl.TEXTURE_2D, actTex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG8, n, 1, 0, gl.RG, gl.UNSIGNED_BYTE, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  S.shapes = { n, nVerts: nV, nGiant: meta.nGiantVerts || 0, tex, model: meta.neurons.map((m) => m.i) };
  $('lblShapes').hidden = false;
  gl.useProgram(prog);
  gl.bindVertexArray(vao);
}

// ---------- the escape moment ----------
// One place decides when "the fly escapes": the onset of a giant-fiber burst (recorded clips: the exported
// escape events; live: the same rule applied to the running simulation). Everything shown for it, the pulse
// down the giant fiber, the rings, the camera push and the jumping fly, is an illustration of that event.
const FX = { slowUntil: 0, threat: '', pulse: -1, pulseT0: -1e9, kick: 0, mvp: null, onsetAt: -1e9, endedAt: -1e9, active: false, quietSince: 0, count: 0, away: false, gfIdx: null };
function escapeOnset(now) {
  if (!S.live) FX.slowUntil = now + 1500;
  FX.onsetAt = now; FX.pulseT0 = now; FX.quietSince = now; FX.kick = 1; FX.count++;
  const fly = $('fly');
  fly.classList.remove('land'); void fly.offsetWidth; fly.classList.add('leap');
  FX.away = true;
  if (!FX.gfIdx) { FX.gfIdx = []; for (let i = 0; i < S.n; i++) if (S.group[i] === 5) FX.gfIdx.push(i); }
  document.querySelectorAll('.ring').forEach((el, k) => {
    const i = FX.gfIdx[k], m = FX.mvp;
    if (i === undefined || !m) return;
    const x = S.pos[i * 3], y = S.pos[i * 3 + 1], z = S.pos[i * 3 + 2];
    const w = m[3] * x + m[7] * y + m[11] * z + m[15];
    el.style.left = `${((m[0] * x + m[4] * y + m[8] * z + m[12]) / w * 0.5 + 0.5) * canvas.clientWidth}px`;
    el.style.top = `${(0.5 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / w * 0.5) * canvas.clientHeight}px`;
    el.classList.remove('go'); void el.offsetWidth; el.classList.add('go');
  });
}
function resetEscape() {
  Object.assign(FX, { pulse: -1, pulseT0: -1e9, kick: 0, onsetAt: -1e9, endedAt: -1e9, active: false, count: 0, away: false });
  $('escape').classList.remove('show', 'on'); FX.state = '';
  $('fly').classList.remove('leap', 'land');
}
// gfHz: giant-fiber rate right now. Call every frame.
function updateEscape(dt, now, gfHz) {
  FX.kick *= Math.exp(-dt / 0.25);
  const firing = gfHz >= 20;
  if (firing) FX.quietSince = now;
  FX.active = firing || now - FX.onsetAt < 900 || (FX.count > 0 && now - FX.quietSince < 500);    // bursts less than half a second apart read as one
  const age = (now - FX.pulseT0) / 520;                      // the pulse takes about half a second to run down
  if (age <= 1.15) FX.pulse = age;
  else if (firing && now - FX.pulseT0 > 700) FX.pulseT0 = now;   // burst continues: another pulse
  else FX.pulse = -1;
  if (FX.away && !firing && now - FX.quietSince > 900 && now - FX.onsetAt > 1400) {   // quiet again: the fly lands
    FX.away = false;
    const fly = $('fly');
    fly.classList.remove('leap'); void fly.offsetWidth; fly.classList.add('land');
  }
  // The panel appears only around an escape: red while the burst lasts, then it lingers long enough to read
  // (and for the fly to land) before fading out. At rest nothing is shown.
  if (FX.active) FX.endedAt = now;
  const box = $('escape'), linger = now - FX.endedAt < 3000 && FX.count > 0, show = FX.active || linger;
  const state = FX.active ? 'on' : show ? 'done' : '';
  $('stage').classList.toggle('esc', FX.active);              // pink frame around the stage (a class is cheaper than :has())
  if (state !== FX.state) {                                   // same label, same place; only its message and colour change
    FX.state = state;
    box.classList.toggle('on', FX.active); box.classList.toggle('show', show);
    if (state) $('escapeTitle').textContent = FX.active ? 'Escape reflex firing' : 'Escape reflex fired';
    const k = $('npKicker');                                  // tight dock: no room for the chip, so the line over the clip title carries the message
    if (state && ESC_DOCK.matches && !ESC_ROOMY.matches) { k.textContent = FX.active ? 'Escape firing' : `Escape fired · ${FX.count}×`; k.dataset.esc = state; }
    else if (k.dataset.esc) { delete k.dataset.esc; k.textContent = S.live ? 'Now showing' : 'Now playing'; }
  }
  if (FX.active) $('escapeSub').textContent = 'The giant fiber is active';
  else if (linger) $('escapeSub').textContent = `${FX.count} time${FX.count === 1 ? '' : 's'} so far`;
}
// Where the escape message lives. Wide layout: a chip in the dock, so nothing sits on top of the brain (Ali: the brain
// is cleanest alone; a label with a line to the neuron was tried and dropped). Narrow layout: a pill at the top of the stage.
const ESC_DOCK = matchMedia('(min-width: 1240px) and (min-aspect-ratio: 5/4)');
const ESC_ROOMY = matchMedia('(min-width: 1520px)');
function homeEscape() {
  const box = $('escape'), docked = ESC_DOCK.matches;
  if (docked && box.parentNode !== $('btnLanes').parentNode) $('btnLanes').before(box);
  else if (!docked && box.parentNode !== $('stage')) $('caption').before(box);
  box.classList.toggle('docked', docked);
}
ESC_DOCK.addEventListener('change', homeEscape);
homeEscape();

// ---------- activity ----------
// Brightness of a neuron follows its spike count in the current 100 ms bin (seed 0), with a fast rise and a
// slower decay, a little like a calcium indicator. This is display smoothing only.
const LUT = Float32Array.from({ length: 256 }, (_, c) => 1 - Math.exp(-c / 3));
function stepActivity(dt) {
  const sp = S.clip && S.spikes[S.clip.clip];
  if (!sp) return;
  const { idx, counts, nActive } = sp;
  const bin = Math.min(S.clip.nBins - 1, Math.floor(S.t * 1000 / S.clip.binMs));
  const kr = 1 - Math.exp(-dt / 0.045), kd = 1 - Math.exp(-dt / 0.2);
  const off = bin * nActive, act = S.act;
  for (let j = 0; j < nActive; j++) {
    const i = idx[j], target = LUT[counts[off + j]], a = act[i];
    act[i] = a + (target - a) * (target > a ? kr : kd);
  }
}

// ---------- data ----------
async function loadBrain() {
  const [meta, buf, index] = await Promise.all([
    fetch('data/brain.json', { cache: 'no-cache' }).then((r) => r.json()),
    fetch('data/brain.bin', { cache: 'no-cache' }).then((r) => r.arrayBuffer()),
    fetch('data/index.json', { cache: 'no-cache' }).then((r) => r.json()),
  ]);
  const n = S.n = meta.n;
  const p16 = new Uint16Array(buf, 0, n * 3);
  const pos = new Float32Array(n * 3);
  for (let i = 0; i < n * 3; i++) pos[i] = p16[i] / 65535 * 2 - 1;
  S.act = new Float32Array(n);
  S.pos = pos;
  attrib('aPos', pos, 3);
  S.group = new Uint8Array(buf.slice(n * 6, n * 7));
  attrib('aGroup', Float32Array.from(S.group), 1);
  attrib('aDriven', Float32Array.from(new Uint8Array(buf, n * 7, n)), 1);
  actBuf = attrib('aAct', S.act, 1);
  const cols = new Float32Array(27);
  GROUPS.forEach((g, i) => cols.set(COLOR[g], i * 3));
  gl.uniform3fv(U.uColors, cols);
  gl.disable(gl.DEPTH_TEST);

  S.clips = index.clips;
  const docs = await Promise.all(S.clips.map((c) => fetch(`data/clips/${c.id}.json`).then((r) => r.json())));
  S.clips.forEach((c, i) => { S.docs[c.id] = docs[i]; });
  // one scale for the input traces across all clips (the noise control is left out, it would dwarf the rest)
  let m = 1e-6, l = 1e-6;
  for (const d of docs) {
    if (d.clip === 'control_noise') continue;
    const f = features(d);
    m = Math.max(m, ...f.motion); l = Math.max(l, ...f.loom);
  }
  S.inputScale = { motion: m, loom: l };
}

function features(d) {
  const v = d.inputs.values, n = d.nBins, z = new Array(n).fill(0);
  const get = (k) => v[k] || z;
  return {
    motion: Array.from({ length: n }, (_, i) => (get('motionL')[i] + get('motionR')[i]) / 2),
    loom: Array.from({ length: n }, (_, i) => get('expandL')[i] + get('expandR')[i] + get('expandOffL')[i] + get('expandOffR')[i]),
  };
}

async function loadSpikes(d) {
  if (S.spikes[d.clip]) return;
  const buf = await fetch(`data/clips/${d.clip}.bin`).then((r) => r.arrayBuffer());
  const nActive = d.nActive;
  S.spikes[d.clip] = { nActive, idx: new Uint32Array(buf, 0, nActive), counts: new Uint8Array(buf, nActive * 4) };
}

// id is a clip ("test_loom_dark") or a silencing variant of one ("test_loom_dark__no-LPLC2")
async function selectClip(id, { keepTime = false } = {}) {
  exitLive();
  if (S.clip) $('welcome').hidden = true;                    // any later choice dismisses the welcome prompt
  const base = S.docs[(id || '').split('__')[0]] || S.docs[S.clips[0].id];
  let d = base;
  if (id !== base.clip && (base.variants || []).some((v) => v.id === id)) {
    d = S.docs[id] || (S.docs[id] = await fetch(`data/clips/${id}.json`).then((r) => r.json()));
  }
  const t = keepTime ? Math.min(S.t, d.score.duration - 0.01) : 0;
  resetEscape();
  S.base = base; S.clip = d; S.t = t; S.prevT = keepTime ? t : -1; S.act.fill(0); S.gfSmooth = 0; S.eyeFrame = -1;
  history.replaceState(null, '', `${location.search}#${d.clip}`);
  document.querySelectorAll('.clip').forEach((b) => b.setAttribute('aria-current', String(b.dataset.id === base.clip)));
  setNowPlaying(d.title + (d.silenced ? `, ${d.silenced.channels.join(' + ')} silenced` : ''), base.score.score);
  renderScore(d);
  renderCut();
  renderTimelineBase();
  const cut = d.silenced ? ` · ${d.silenced.channels.join(' + ')} silenced` : '';
  $('nowTitle').textContent = d.title;
  $('nowBlurb').textContent = (d.blurb || '') + (d.silenced ? ` · ${d.silenced.channels.join(' + ')} silenced` : '');
  $('caption').innerHTML = `<b>${d.title}</b>${cut} · simulated fruit fly brain, FlyWire connectome · Fly Score ${d.score.score} (provisional)`;
  await Promise.all([loadEye(base), loadSpikes(d)]);
}

// ---------- cut a pathway ----------
const cutLabel = (channels) => `No ${channels.join(' + ')}`;
function renderCut() {
  const base = S.base, vars = base.variants || [];
  $('cutBox').hidden = vars.length === 0;
  if (!vars.length) return;
  const el = $('cutButtons');
  el.innerHTML = '';
  const add = (label, id, cls) => {
    const b = document.createElement('button');
    b.type = 'button'; b.textContent = label; b.className = cls;
    b.setAttribute('aria-pressed', String(S.clip.clip === id));
    b.onclick = () => selectClip(id, { keepTime: true });
    el.appendChild(b);
  };
  add('Intact', base.clip, 'intact');
  for (const v of vars) add(cutLabel(v.channels), v.id, '');
  const s = S.clip.silenced;
  $('cutNote').textContent = s
    ? `${s.nNeurons} neurons silenced: their outgoing connections are set to zero and they receive no input. One simulation run.`
    : 'Silence a group of neurons and replay the same clip.';
}

// ---------- what the eye receives ----------
const eyeCanvas = $('eyeCanvas'), ectx = eyeCanvas.getContext('2d');
async function loadEye(base) {
  const has = !!base.eye;
  eyeCanvas.style.display = has ? 'block' : 'none';
  $('eyeNote').textContent = has ? '40 × 30 grayscale facets, the input to the motion and looming detectors.'
    : base.category === 'Games' ? 'Not shown for game footage. Pick a synthetic sample or a test clip to see the input.'
      : 'No picture of this video is stored, only the simulated reaction. Pick a synthetic sample or a test clip to see the input.';
  if (has && !S.eye[base.clip]) {
    S.eye[base.clip] = new Uint8Array(await fetch(`data/clips/${base.clip}.eye.bin`).then((r) => r.arrayBuffer()));
    S.eyeFrame = -1;
  }
}
function drawEye() {
  const base = S.base, px = base && base.eye && S.eye[base.clip];
  if (!px) return;
  const { w, h, fps, n } = base.eye;
  const f = Math.max(0, Math.min(n - 1, Math.floor(S.t * fps)));
  if (f === S.eyeFrame) return;
  S.eyeFrame = f;
  drawFacets(px, f * w * h, 1);
}
function drawFacets(px, off, scale) {          // px: brightness per facet, 0-255 (scale 1) or 0-1 (scale 255)
  const w = 40, h = 30;
  const dpr = Math.min(window.devicePixelRatio || 1, 2), cw = 246, ch = 186;
  if (eyeCanvas.width !== cw * dpr) { eyeCanvas.width = cw * dpr; eyeCanvas.height = ch * dpr; }
  ectx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ectx.clearRect(0, 0, cw, ch);
  const cell = cw / (w + 0.5), r = cell * 0.46;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const v = px[off + y * w + x] * scale;
      ectx.fillStyle = `rgb(${v * 0.86 | 0},${v * 0.95 | 0},${v})`;
      ectx.beginPath();
      ectx.arc((x + 0.5 + (y % 2) * 0.5) * cell, (y + 0.5) * cell + 1, r, 0, 6.2832);   // offset rows, like facets
      ectx.fill();
    }
  }
}

// ---------- live mode: the model runs in this browser, on your own stimulus ----------
const GROUP_INDEX = { opticL: 0, opticR: 1, mushroom: 2, central: 3, lateral: 4, giant: 5, descending: 6 };
const noiseRef = (g) => S.docs[S.clips[0].id].regions[g].noiseRefHz;
const gradeOf = (s) => (s >= 85 ? 'Full alarm' : s >= 70 ? 'Alarmed' : s >= 55 ? 'Alert' : s >= 40 ? 'Stirred' : 'Unbothered');   // as in export_results.py
function enterLive() {
  if (S.live) return;
  tourEnd();
  $('welcome').hidden = true;
  if (!S.liveObj) {
    const stage = document.createElement('canvas');
    stage.width = 320; stage.height = 240;
    S.liveObj = new Live({ n: S.n, group: S.group.slice(), stage,
      onStatus: (t) => { $('liveStatus').textContent = t; },
      onGfSpike: () => { if (S.sound && audio) click(audio.currentTime); } });
    const pad = S.liveObj.pad;
    const move = (e) => { const r = eyeCanvas.getBoundingClientRect(); pad.x = (e.clientX - r.left) / r.width * 320; pad.y = (e.clientY - r.top) / r.height * 240; };
    eyeCanvas.addEventListener('pointermove', (e) => { if (S.live) { move(e); pad.over = true; } });
    eyeCanvas.addEventListener('pointerleave', () => { pad.over = false; });
    eyeCanvas.addEventListener('pointerdown', (e) => { if (S.live) { eyeCanvas.setPointerCapture(e.pointerId); move(e); pad.down = true; } });
    eyeCanvas.addEventListener('pointerup', (e) => { pad.down = false; const r = eyeCanvas.getBoundingClientRect(); pad.over = e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom; });
    eyeCanvas.addEventListener('pointercancel', () => { pad.down = false; pad.over = false; });
  }
  S.live = S.liveObj;
  S.live.refs = { opticL: noiseRef('opticL'), opticR: noiseRef('opticR'), giant: noiseRef('giant'), descending: noiseRef('descending') };
  S.live.resetScore();
  S.live.start();
  setPlaying(false);
  S.act.fill(0); S.gfSmooth = 0;
  resetEscape();
  document.body.classList.add('live');
  history.replaceState(null, '', `${location.search}#live`);
  document.querySelectorAll('.clip').forEach((b) => b.setAttribute('aria-current', String(b.dataset.id === 'live')));
  setNowPlaying('Live: your input', null);
  $('liveControls').hidden = false; $('cutBox').hidden = true;
  $('nowTitle').textContent = 'Live';
  $('nowBlurb').textContent = 'The whole brain, simulated in this browser, watching what you show it';
  eyeCanvas.style.display = 'block';
  setLiveSource('pad');
  $('scoreBox').querySelector('.eyebrow').innerHTML = 'Fly Score <span class="tag">live estimate</span>';
  $('caption').innerHTML = '<b>Live</b> · simulated fruit fly brain, FlyWire connectome, running in the browser';
}
function exitLive() {
  if (!S.live) return;
  if (GAME.on) setGame(false);
  S.live.stop();
  S.live = null;
  document.body.classList.remove('live');
  $('liveControls').hidden = true;
  $('scoreBox').querySelector('.eyebrow').innerHTML = 'Fly Score <span class="tag">provisional</span>';
  $('scoreBox').querySelector('.fine').textContent = 'How strongly the simulated visual system responds. Not a rating of what it watched.';
  setPlaying(true);
}
async function setLiveSource(src, file) {
  const live = S.liveObj;
  if (src === 'camera') {
    try { live.stopCamera(); await live.useCamera(); } catch (err) { $('liveStatus').textContent = `Camera not available: ${err.message}`; src = 'pad'; }
  } else if (src === 'screen') {
    try { await live.useScreen(); $('liveStatus').textContent = ''; live.onSourceEnded = () => setLiveSource('pad'); }
    catch (err) { $('liveStatus').textContent = 'No tab or window was shared.'; src = live.source === 'screen' ? 'pad' : live.source; if (src === 'pad') live.stopCamera(); }
  } else if (src === 'file') {
    try { await live.useVideoFile(file); $('liveStatus').textContent = ''; }
    catch (err) { $('liveStatus').textContent = 'This browser cannot play that video format. Try an H.264 MP4 or a WebM file.'; live.stopCamera(); src = 'pad'; }
  } else live.stopCamera();
  live.resetScore(); live.escapes = 0;
  $('srcPad').setAttribute('aria-pressed', String(src === 'pad'));
  $('srcCam').setAttribute('aria-pressed', String(src === 'camera'));
  $('srcFile').setAttribute('aria-pressed', String(src === 'file'));
  $('srcScreen').setAttribute('aria-pressed', String(src === 'screen'));
  if (src !== 'pad' && GAME.on) setGame(false);
  $('padButtons').hidden = src !== 'pad';
  $('eyeNote').textContent = src === 'pad' ? 'Point here to hold up a dark disc; press and hold to bring it closer. Or use the buttons.'
    : src === 'camera' ? 'Camera frames stay in this tab. Only this 40 × 30 image is computed from them.'
    : src === 'screen' ? 'Watching the tab or window you picked. Nothing is recorded; only this 40 × 30 image is computed.'
      : `Playing ${live.fileName} on a loop. The file stays on this computer.`;
  if (src === 'file') $('caption').innerHTML = '<b>Live</b> · your video, shown to a simulated fruit fly brain running in the browser';
}
function showVideoFile(file) {
  if (!file || !file.type.startsWith('video/')) return;
  enterLive();
  setLiveSource('file', file);
}
function threatSide(live) {                                         // which side's escape neurons (DNp02/04/11) fired
  const l = live.escL, r = live.escR;
  return Math.max(l, r) < 3 || Math.abs(l - r) < 0.25 * Math.max(l, r) ? '' : l > r ? 'left' : 'right';
}
function stepLive(dt) {
  const act = S.act, tg = S.live.target, kr = 1 - Math.exp(-dt / 0.045), kd = 1 - Math.exp(-dt / 0.2);
  for (let i = 0; i < act.length; i++) { const a = act[i], t = tg[i]; if (a !== t) act[i] = a + (t - a) * (t > a ? kr : kd); }
}
function updateHudLive(dt, now) {
  const live = S.live;
  for (const g of REGION_ROWS) {
    const hz = live.rates[GROUP_INDEX[g]], nr = noiseRef(g);
    $(`b_${g}`).style.width = `${nr > 0 ? Math.min(1, hz / nr) * 100 : 0}%`;
    $(`v_${g}`).textContent = nr === 0 && hz === 0 ? 'silent' : `${hz < 10 ? hz.toFixed(1) : hz.toFixed(0)} Hz`;
  }
  S.gfSmooth += (Math.min(1, live.rates[5] / noiseRef('giant')) - S.gfSmooth) * (1 - Math.exp(-dt / 0.15));
  $('vignette').style.opacity = (S.gfSmooth * 0.55).toFixed(3);
  if (live.escapeNow) {
    live.escapeNow = false;
    FX.threat = threatSide(live);
    $('fly').classList.toggle('away-left', FX.threat === 'right');   // jump away from the threat (our rule)
    escapeOnset(now);
  }
  if (FX.active && !FX.threat) FX.threat = threatSide(live);         // the side neurons can lag the giant fiber slightly
  updateEscape(dt, now, live.rates[5]);
  if (FX.active && FX.threat) $('escapeSub').textContent = `Giant fiber active · threat on the ${FX.threat}`;
  const sn = live.senses, parts = [];
  if (sn.sugar || sn.bitter || live.mn9 > 1) parts.push(`Feeding motor neuron MN9: ${live.mn9.toFixed(0)} Hz${live.mn9 > 20 ? ' (proboscis out)' : ''}`);
  if (sn.touch || live.touchDn > 10) parts.push(`Touch-driven descending neurons: ${live.touchDn.toFixed(0)} Hz`);
  $('senseOut').textContent = parts.join(' · ');
  const sc = live.getScore();
  setScore(sc.score, gradeOf(sc.score), false);
  if (Math.floor(now / 250) !== S.liveScoreTick) {                 // refresh the detail rows four times a second
    S.liveScoreTick = Math.floor(now / 250);
    $('scoreBox').querySelector('.fine').textContent = `Running average over the last ${sc.seconds.toFixed(0)} s of what you showed it, simulated on this machine. ${live.escapes} escape burst${live.escapes === 1 ? '' : 's'}.`;
    $('scoreParts').innerHTML = [['Visual drive', sc.visual, 30], ['Escape', sc.escape, 30], ['Motor', sc.motor, 25]].map(([name, v, max]) =>
      `<div class="row"><span>${name}</span><span class="v">${v.toFixed(1)} / ${max}</span><span class="bar"><i style="width:${Math.min(100, v / max * 100)}%"></i></span></div>`).join('') +
      '<p class="fine">One run with a 0.6 ms step; recorded clips use three runs at 0.1 ms.</p>';
  }
  const warm = live.ready && live.simT > 0.5;                     // model loaded and running
  $('padThrow').disabled = $('padSweep').disabled = !warm || !!live.pad.anim;
  const pace = live.cost < 0.95 ? 'real time' : `${(1 / live.cost).toFixed(2)}× real time (this device is too slow)`;
  $('liveInfo').textContent = !live.ready ? 'Live · loading'
    : window.innerWidth < 520 ? `Live · ${pace} · ${live.escapes} escape${live.escapes === 1 ? '' : 's'} · score ${sc.score}`
      : `Live · ${pace} · ${Math.round(Math.min(1, live.cost) * 100)} % of one core · ${live.escapes} escape burst${live.escapes === 1 ? '' : 's'} · Fly Score ${sc.score} (live)`;
}
function drawTimelineLive() {
  const live = S.live, dpr = Math.min(window.devicePixelRatio || 1, 2), w = tl.clientWidth, h = tl.clientHeight;
  if (tl.width !== w * dpr) { tl.width = w * dpr; tl.height = h * dpr; }
  tctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const all = [
    ['Your input: motion', [0.78, 0.82, 0.88], live.hist.motion, S.inputScale.motion],
    ['Your input: looming', [0.78, 0.82, 0.88], live.hist.loom, S.inputScale.loom],
    ['Optic lobes', COLOR.opticL, live.hist.optic, (noiseRef('opticL') + noiseRef('opticR')) / 2],
    ['Descending neurons', COLOR.descending, live.hist.descending, noiseRef('descending')],
    ['Giant fiber (escape)', COLOR.giant, live.hist.giant, noiseRef('giant')],
  ];
  const pick = detailed() ? all : [all[2], all[4]];          // the last 10 seconds, newest on the right
  paintLanes(tctx, w, h, pick.map(([label, color]) => ({ label, color })), pick.map(([, , v, scale]) => Array.from(v, (x) => x / scale)), true, [], 10);
}

// ---------- result card: one image to share ----------
function makeCard() {                                          // 1200 x 630, in the look of the page: warm paper, the brain in its dark stage, a white score card
  const W = 1200, H = 630, c = document.createElement('canvas');
  c.width = W; c.height = H;
  const x = c.getContext('2d');
  const INK = '#15131c', INK2 = '#47435a', MUTED = '#7b768b', ESC = '#ff3d6b';
  const fam = getComputedStyle(document.body).fontFamily;
  const font = (px, wt = 500) => { x.font = `${wt} ${px}px ${fam}`; };
  const track = (em) => { if ('letterSpacing' in x) x.letterSpacing = em; };
  const rr = (X, Y, w, h, r) => { x.beginPath(); x.roundRect(X, Y, w, h, r); };
  const irid = (x0, x1) => { const g = x.createLinearGradient(x0, 0, x1, 0); g.addColorStop(0, '#ff9fd2'); g.addColorStop(0.46, '#c7a2ff'); g.addColorStop(1, '#86c9ff'); return g; };
  const wrap = (text, maxW, maxLines) => {                   // greedy word wrap; the last allowed line ends with an ellipsis
    const out = []; let line = '';
    for (const w of text.split(' ')) {
      const t = line ? line + ' ' + w : w;
      if (x.measureText(t).width <= maxW || !line) line = t; else { out.push(line); line = w; }
    }
    out.push(line);
    if (out.length > maxLines) { out.length = maxLines; let l = out[maxLines - 1]; while (l && x.measureText(l + '…').width > maxW) l = l.slice(0, -1); out[maxLines - 1] = l.trimEnd() + '…'; }
    return out;
  };

  const live = S.live, sc = live ? live.getScore() : null, d = S.clip;
  const score = live ? sc.score : d.score.score, grade = live ? gradeOf(sc.score) : d.score.grade;
  const what = live ? (live.source === 'camera' ? 'My webcam' : live.source === 'file' ? 'My video' : GAME.on ? 'Sneak-up game' : 'Stimulus pad')
    : d.title + (d.silenced ? `, ${d.silenced.channels.join(' + ')} silenced` : '');
  const escapes = live ? live.escapes : d.escapeEvents.length;

  // paper, with the page's faint colour wash
  x.fillStyle = '#f3efe7'; x.fillRect(0, 0, W, H);
  for (const [gx, gy, col] of [[0, 0, 'rgba(255,159,210,0.28)'], [W * 0.42, H, 'rgba(134,201,255,0.24)']]) {
    const g = x.createRadialGradient(gx, gy, 0, gx, gy, 520); g.addColorStop(0, col); g.addColorStop(1, 'rgba(243,239,231,0)');
    x.fillStyle = g; x.fillRect(0, 0, W, H);
  }

  // the stage: a fresh frame of the brain, copied before the browser clears it
  const SX = 452, SY = 30, SW = 718, SH = 570;
  draw();
  x.save();
  x.shadowColor = 'rgba(42,32,96,0.35)'; x.shadowBlur = 44; x.shadowOffsetY = 20;
  rr(SX, SY, SW, SH, 46); x.fillStyle = '#04060a'; x.fill();
  x.restore();
  x.save(); rr(SX, SY, SW, SH, 46); x.clip();
  const hasLanes = !live && d.regions, lift = hasLanes ? 34 : 0;
  const k = Math.max(SW / canvas.width, (SH - lift) / canvas.height) * 1.12, bw = canvas.width * k, bh = canvas.height * k;
  x.drawImage(canvas, SX + SW / 2 - bw / 2, SY + (SH - lift) / 2 - bh / 2, bw, bh);
  const vg = x.createRadialGradient(SX + SW / 2, SY + SH * 0.46, SH * 0.5, SX + SW / 2, SY + SH * 0.46, SW * 0.78);
  vg.addColorStop(0, 'rgba(0,0,0,0)'); vg.addColorStop(1, 'rgba(0,0,0,0.5)'); x.fillStyle = vg; x.fillRect(SX, SY, SW, SH);
  x.restore();
  if (hasLanes) {                                            // the response over the whole clip, as in the dock
    const fp = document.createElement('canvas'); fp.width = 1200; fp.height = 108;
    drawFingerprint(fp, d, { dark: false, pad: 10 });
    const DX = SX + 22, DW = SW - 44, DY = SY + SH - 92, DH = 70;
    x.save(); x.shadowColor = 'rgba(0,0,0,0.45)'; x.shadowBlur = 26; x.shadowOffsetY = 10; rr(DX, DY, DW, DH, 26); x.fillStyle = '#fff'; x.fill(); x.restore();
    font(11, 800); track('0.1em'); x.fillStyle = MUTED; x.textBaseline = 'middle';
    x.fillText('RESPONSE', DX + 22, DY + DH / 2 - 8); x.fillText(`OVER ${d.score.duration.toFixed(0)} S`, DX + 22, DY + DH / 2 + 8); track('0em');
    x.drawImage(fp, DX + 118, DY + 8, DW - 136, DH - 16);
  }

  // brand
  const LX = 48, LW = 372;
  x.textBaseline = 'alphabetic';
  rr(LX, 40, 42, 42, 13); x.fillStyle = INK; x.fill();
  for (let i = 0; i < 7; i++) {                              // compound-eye mark: six dots around an iridescent one
    const ang = i * Math.PI / 3, cx = LX + 21 + (i < 6 ? Math.cos(ang) * 9.5 : 0), cy = 61 + (i < 6 ? Math.sin(ang) * 9.5 : 0);
    x.beginPath(); x.arc(cx, cy, 3.6, 0, 6.2832); x.fillStyle = i < 6 ? '#fff' : irid(LX + 15, LX + 27); x.fill();
  }
  font(28, 850); track('-0.04em'); x.fillStyle = INK; x.fillText('FlyReact', LX + 54, 71);
  font(19, 650); track('-0.01em'); x.fillStyle = INK2; x.fillText('A simulated fly brain reacting to', LX, 128);
  track('-0.045em'); x.fillStyle = INK;
  let tpx = 42, title;
  for (; tpx >= 30; tpx -= 6) { font(tpx, 850); title = wrap(what, LW, 3); if (title.length <= 2) break; }   // long names get smaller type
  title.length = Math.min(title.length, 2);
  title.forEach((l, i) => x.fillText(l, LX, 174 + i * 44));

  // score card
  const CY = title.length > 1 ? 246 : 214, CH = 214;
  x.save(); x.shadowColor = 'rgba(42,32,96,0.22)'; x.shadowBlur = 40; x.shadowOffsetY = 18; rr(LX, CY, LW, CH, 32); x.fillStyle = '#fff'; x.fill(); x.restore();
  font(12, 800); track('0.12em'); x.fillStyle = MUTED; x.fillText('FLY SCORE', LX + 24, CY + 37);
  const tag = live ? 'LIVE ESTIMATE' : 'PROVISIONAL'; font(11, 800);
  const tw = x.measureText(tag).width + 22;
  rr(LX + LW - 22 - tw, CY + 20, tw, 26, 13); x.strokeStyle = INK; x.lineWidth = 1.5; x.stroke();
  x.fillStyle = INK; x.fillText(tag, LX + LW - 22 - tw + 11, CY + 37.5);
  const GX = LX + 86, GY = CY + 124, GR = 56;
  x.lineWidth = 11; x.lineCap = 'round';
  x.beginPath(); x.arc(GX, GY, GR, 0, 6.2832); x.strokeStyle = '#efebe4'; x.stroke();
  if (score > 0) { x.beginPath(); x.arc(GX, GY, GR, -Math.PI / 2, -Math.PI / 2 + 6.2832 * Math.min(1, score / 100)); x.strokeStyle = irid(GX - GR, GX + GR); x.stroke(); }
  font(50, 850); track('-0.05em'); x.fillStyle = INK; x.textAlign = 'center'; x.textBaseline = 'middle';
  x.fillText(String(score), GX - 1, GY + 3); x.textAlign = 'left';
  font(21, 800); track('-0.02em');
  const RX = LX + 172, gw = x.measureText(grade).width + 48;
  rr(RX, GY - 50, gw, 44, 22); x.fillStyle = INK; x.fill();
  x.beginPath(); x.arc(RX + 20, GY - 28, 5.5, 0, 6.2832); x.fillStyle = irid(RX + 14, RX + 26); x.fill();
  x.fillStyle = '#fff'; x.fillText(grade, RX + 34, GY - 27);
  const escText = `${escapes} escape burst${escapes === 1 ? '' : 's'}`;
  font(15.5, 750); track('0em');
  const ew = x.measureText(escText).width + 38;
  rr(RX, GY + 8, ew, 36, 18); x.fillStyle = escapes ? '#ffe3ea' : '#f2efe9'; x.fill();
  x.beginPath(); x.arc(RX + 17, GY + 26, 4.5, 0, 6.2832); x.fillStyle = escapes ? ESC : MUTED; x.fill();
  x.fillStyle = escapes ? '#b3123c' : INK2; x.fillText(escText, RX + 28, GY + 27);
  x.textBaseline = 'alphabetic';
  if (GAME.on && GAME.best) { font(14, 700); x.fillStyle = INK2; x.fillText(`Sneak-up game: caught in ${GAME.best.toFixed(1)} s`, LX + 24, CY + CH - 16); }

  // what this is, and what it is not
  font(15.5, 550); x.fillStyle = INK2;
  const note = wrap('A simulated fruit fly brain: 138,639 neurons wired by the FlyWire connectome. The score is how strongly its visual system reacts, not a rating. No real fly was involved.', LW, 5);
  note.forEach((l, i) => x.fillText(l, LX, H - 30 - (note.length - 1 - i) * 22));
  return c;
}
function saveCard() {
  makeCard().toBlob((blob) => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob); a.download = 'flyreact-result.png';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    toast('Saved flyreact-result.png');
  }, 'image/png');
}

// ---------- record a live reaction as a clip ----------
const b64 = (u8) => { let s = ''; for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000)); return btoa(s); };
function buildRecording(r, title) {
  const nBins = r.bins.length, G = GROUP_INDEX, groups = ['opticL', 'opticR', 'mushroom', 'central', 'lateral', 'giant', 'descending'];
  const regions = {};
  for (const g of groups) {
    const rate = r.bins.map((b) => +b.rates[G[g]].toFixed(3)), ref = noiseRef(g);
    regions[g] = { rateHz: rate, level: rate.map((x) => +(ref > 0 ? Math.min(1, x / ref) : 0).toFixed(4)), sdHz: rate.map(() => 0), noiseRefHz: ref };
  }
  const gfRate = regions.giant.rateHz, events = [];
  let quiet = 99;
  gfRate.forEach((hz, k) => { if (hz >= 20) { if (quiet >= 5) events.push({ t: +(k / 10).toFixed(2), seedsAgreeing: 1 }); quiet = 0; } else quiet++; });
  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length, cv = (x) => (1 - Math.exp(-3 * x)) / (1 - Math.exp(-3));
  const visual = 30 * cv((mean(regions.opticL.level) + mean(regions.opticR.level)) / 2);
  const escape = 30 * cv(0.5 * mean(regions.giant.level) + 0.5 * mean(gfRate.map((hz) => (hz >= 20 ? 1 : 0))));
  const motor = 25 * cv(mean(regions.descending.level));
  const score = Math.round((visual + escape + motor) / 85 * 100);
  const active = new Map();                                   // neurons that fired at all -> column
  for (const b of r.bins) for (const i of b.idx) if (!active.has(i)) active.set(i, 0);
  const idx = Uint32Array.from([...active.keys()].sort((p, q) => p - q));
  idx.forEach((i, k) => active.set(i, k));
  const counts = new Uint8Array(nBins * idx.length);
  r.bins.forEach((b, k) => { for (let j = 0; j < b.idx.length; j++) counts[k * idx.length + active.get(b.idx[j])] = b.cnt[j]; });
  const id = 'live_' + title.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '').slice(0, 30) + '_' + Date.now().toString(36);
  const zeros = r.inputs.map(() => 0);
  const doc = { format: 'flyreact-results/1.1', clip: id, title, category: 'Recorded live', blurb: 'Recorded live in the browser, one run',
    binMs: 100, nBins, seeds: 1, regions, escapeEvents: events, nActive: idx.length, gfSpikes: r.gf,
    score: { score, grade: gradeOf(score), provisional: true, visualDrive: +visual.toFixed(1), escape: +escape.toFixed(1), motor: +motor.toFixed(1),
      novelty: null, escapeEvents: events.length, duration: nBins / 10 },
    inputs: { features: ['motionL', 'motionR', 'expandL', 'expandR', 'expandOffL', 'expandOffR'],
      values: { motionL: r.inputs.map((x) => +x.motion.toFixed(5)), motionR: r.inputs.map((x) => +x.motion.toFixed(5)), expandL: r.inputs.map((x) => +x.loom.toFixed(5)), expandR: zeros, expandOffL: zeros, expandOffR: zeros } },
    meta: { simulated: true, recordedLive: true, model: 'Shiu et al. model, in-browser version, 0.6 ms step, one run', connectome: 'FlyWire v783', recordedAt: new Date().toISOString().slice(0, 10) } };
  return { doc, idx, counts };
}
function addClipToList(doc) {
  const el = $('clips');
  if (!el.querySelector('h2[data-rec]')) { const h = Object.assign(document.createElement('h2'), { textContent: 'Recorded live' }); h.dataset.rec = '1'; el.appendChild(h); }
  const b = document.createElement('button');
  b.type = 'button'; b.className = 'clip'; b.dataset.id = doc.clip; b.dataset.cat = 'recorded';
  b.innerHTML = '<span class="t"><b></b><span></span></span><span class="s"></span>';
  b.querySelector('b').textContent = doc.title; b.querySelector('.t span').textContent = doc.blurb; b.querySelector('.s').textContent = doc.score.score; b.querySelector('.s').dataset.score = doc.score.score;
  b.onclick = () => { tourEnd(); selectClip(doc.clip); };
  el.appendChild(b);
  renderCrateTabs();
}
// seconds of live reaction -> a clip in this session; with save, also a .flyreact.json file (see pipeline/import_recording.py)
function recordLive(title, seconds = 20, save = true) {
  return new Promise((resolve) => {
    const live = S.live, t0 = performance.now();
    $('btnRecord').disabled = true;
    const tick = setInterval(() => { $('liveStatus').textContent = `Recording the reaction… ${Math.max(0, seconds - (performance.now() - t0) / 1000).toFixed(0)} s left`; }, 250);
    live.startRecording(seconds, (r) => {
      clearInterval(tick);
      const { doc, idx, counts } = buildRecording(r, title);
      S.docs[doc.clip] = doc; S.spikes[doc.clip] = { nActive: idx.length, idx, counts };
      addClipToList(doc);
      $('btnRecord').disabled = false;
      $('liveStatus').textContent = `Recorded "${title}": Fly Score ${doc.score.score}, ${doc.escapeEvents.length} escape burst${doc.escapeEvents.length === 1 ? '' : 's'}. It is in the clip list (All clips).`;
      if (save) {
        const blob = new Blob([JSON.stringify({ doc, spikes: { idx: b64(new Uint8Array(idx.buffer)), counts: b64(counts) } })], { type: 'application/json' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob); a.download = `${doc.clip}.flyreact.json`; a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 2000);
      }
      resolve(doc);
    });
  });
}

// ---------- game: sneak up on the fly ----------
// An object straight ahead comes closer as the pointer moves toward the centre of the pad. Reaching the centre
// without a giant-fiber burst wins. Nothing is tuned for the game: the fly "escapes" by the same rule as everywhere
// else in the viewer.
const GAME = { on: false, state: 'idle', t0: 0, escapes0: 0, best: null, toastUntil: 0 };
try { GAME.best = Number(localStorage.getItem('flyreact.sneakBest')) || null; } catch { /* storage unavailable */ }
function toast(text, win) {
  const el = $('toast');
  el.textContent = text; el.classList.toggle('win', !!win); el.classList.add('show');
  GAME.toastUntil = performance.now() + 3200;
}
function setGame(on) {
  const pad = S.liveObj.pad;
  GAME.on = on; GAME.state = 'idle';
  pad.game = on ? { closeness: 0 } : null;
  $('padGame').setAttribute('aria-pressed', String(on));
  $('gameMsg').hidden = !on;
  $('padThrow').hidden = $('padSweep').hidden = on;
}
function updateGame(now) {
  if (now > GAME.toastUntil) $('toast').classList.remove('show');
  if (!GAME.on || !S.live) return;
  const live = S.live, pad = live.pad;
  const dist = Math.hypot(pad.x - 160, pad.y - 120) / 112;                       // 0 at the centre, 1 at the rim
  const closeness = pad.over ? Math.max(0, Math.min(1, 1 - dist)) : 0;
  const msg = $('gameMsg'), best = GAME.best ? ` Best: ${GAME.best.toFixed(1)} s.` : '';
  if (GAME.state === 'idle' || GAME.state === 'done') {
    pad.game.closeness = GAME.state === 'done' ? pad.game.closeness * 0.9 : 0;   // object withdraws
    if (GAME.state === 'idle') msg.textContent = `Put the pointer on the rim of the pad to start.${best}`;
    if (closeness < 0.06 && pad.over && live.ready && live.simT > 0.5 && now - GAME.t0 > 800) { GAME.state = 'armed'; }
    return;
  }
  pad.game.closeness = closeness;
  if (GAME.state === 'armed') {
    msg.textContent = 'Now move toward the centre. Slowly: the fly reacts to how fast you grow.';
    if (!pad.over) GAME.state = 'idle';
    else if (closeness > 0.1) { GAME.state = 'approach'; GAME.t0 = now; GAME.escapes0 = live.escapes; }
    return;
  }
  const secs = (now - GAME.t0) / 1000;                                           // state: approach
  msg.textContent = `${Math.round(closeness * 100)} % of the way · ${secs.toFixed(1)} s`;
  if (live.escapes > GAME.escapes0) {
    GAME.state = 'done'; GAME.t0 = now;
    msg.textContent = `It got away at ${Math.round(closeness * 100)} %. Back to the rim to try again.${best}`;
    toast(`It got away at ${Math.round(closeness * 100)} %`);
  } else if (!pad.over) {
    GAME.state = 'idle';
  } else if (closeness >= 0.96) {
    GAME.state = 'done'; GAME.t0 = now;
    const record = !GAME.best || secs < GAME.best;
    if (record) { GAME.best = secs; try { localStorage.setItem('flyreact.sneakBest', secs.toFixed(2)); } catch { /* ignore */ } }
    msg.textContent = `Caught it in ${secs.toFixed(1)} s${record ? ', a new best' : ''}. Back to the rim to go again. Best: ${GAME.best.toFixed(1)} s.`;
    toast(`Caught it in ${secs.toFixed(1)} s${record ? ' · new best' : ''}`, true);
  }
}
function drawGameGuide() {            // rim, centre target and pointer, drawn over the facets
  if (!GAME.on) return;
  const pad = S.live.pad, k = 246 / 320;
  ectx.lineWidth = 1.5;
  ectx.strokeStyle = GAME.state === 'armed' || GAME.state === 'approach' ? 'rgba(150,162,255,0.95)' : 'rgba(150,162,255,0.5)';
  ectx.beginPath(); ectx.arc(160 * k, 120 * k, 112 * k, 0, 6.2832); ectx.stroke();
  ectx.beginPath(); ectx.arc(160 * k, 120 * k, 4, 0, 6.2832); ectx.stroke();
  if (pad.over) { ectx.fillStyle = 'rgba(190,198,255,1)'; ectx.beginPath(); ectx.arc(pad.x * k, pad.y * k, 3, 0, 6.2832); ectx.fill(); }
}

// ---------- sound: one click per giant-fiber spike ----------
function click(when) {
  const src = audio.createBufferSource(), g = audio.createGain();
  src.buffer = clickBuf; g.gain.value = 0.22;
  src.connect(g).connect(audio.destination);
  src.start(when);
}
let audio = null, clickBuf = null;
function playSpikes(t0, t1) {
  const sp = S.clip.gfSpikes;
  if (!S.sound || !sp || !audio) return;
  for (let k = 0; k < sp.length; k++) {
    if (sp[k] <= t0) continue;
    if (sp[k] > t1) break;
    click(audio.currentTime + (sp[k] - t0) / (S.eff || S.speed));
  }
}
function setSound(on) {
  S.sound = on;
  if (on && !audio) {
    audio = new AudioContext();
    const n = Math.floor(audio.sampleRate * 0.004);
    clickBuf = audio.createBuffer(1, n, audio.sampleRate);
    const d = clickBuf.getChannelData(0);
    for (let i = 0; i < n; i++) d[i] = (Math.random() * 2 - 1) * Math.exp(-i / (n * 0.22));
  }
  if (on) audio.resume();
}

// ---------- guided tour ----------
const TOUR = [
  { clip: 'control_gray', secs: 6, text: 'A blank gray screen. Nothing fires: this model has no activity of its own, so everything you see next is caused by the video.' },
  { clip: 'test_bar_right', secs: 8, text: 'A dark bar sweeps sideways. Motion-sensitive neurons in both optic lobes respond, but the giant fiber, the fly\'s escape neuron, stays silent.' },
  { clip: 'test_loom_dark', t0: 0.3, secs: 9, text: 'Now a dark disc grows, as if something were approaching. Each approach sets off a burst in the giant fiber.' },
  { clip: 'test_loom_dark__no-LPLC2-LC4', t0: 0.3, secs: 9, text: 'The same clip with 314 looming-detector neurons silenced. The optic lobes still respond, but the escape signal drops by more than 90 %.' },
  { clip: 'html_invaders', secs: 9, text: 'A space shooter, drawn by code. Objects keep coming at the fly, so the escape circuit hardly rests.' },
  { clip: 'wardogs_fps', secs: 10, text: 'First-person shooter gameplay. Only the simulated brain is shown, never the footage. Now pick a clip and explore.' },
];
let tour = null;
async function tourGo(i) {
  $('welcome').hidden = true;
  if (i >= TOUR.length) return tourEnd();
  tour = { i, until: Infinity };
  const st = TOUR[i];
  await selectClip(st.clip);
  if (!tour || tour.i !== i) return;
  S.t = st.t0 || 0; S.prevT = S.t - 0.001;
  setPlaying(true);
  $('tourText').textContent = st.text;
  $('tourStep').textContent = `${i + 1} of ${TOUR.length}`;
  $('tour').style.setProperty('--p', String((i + 1) / TOUR.length));
  $('tourNext').textContent = i === TOUR.length - 1 ? 'Finish' : 'Next';
  $('tour').hidden = false;
  tour.until = performance.now() + st.secs * 1000;
}
function tourEnd() { tour = null; $('tour').hidden = true; }

// ---------- the clip crate: a record in the dock shows what is playing; tapping it opens every clip as a sleeve ----------
function setNowPlaying(title, score) {
  $('npKicker').textContent = S.live ? 'Now showing' : 'Now playing';
  $('npTitle').textContent = title;
  $('npScore').textContent = score == null ? '' : score;
  $('npScore').hidden = score == null;
  $('btnCrate').title = `${title}. Open the list of clips`;
}
function renderCrateTabs() {
  const tabs = $('crateTabs'), list = $('clips');
  tabs.innerHTML = '';
  for (const h of list.querySelectorAll('h2')) {
    let n = 0;
    for (let el = h.nextElementSibling; el && el.tagName !== 'H2'; el = el.nextElementSibling) n++;
    const b = document.createElement('button');
    b.type = 'button'; b.innerHTML = '<span></span><i></i>';
    b.firstChild.textContent = h.textContent; b.lastChild.textContent = n;
    b.onclick = () => { list.scrollTo({ top: h.offsetTop - list.offsetTop - 6, behavior: crateCalm() ? 'auto' : 'smooth' }); };
    b._h = h;
    tabs.appendChild(b);
  }
  markCrateTab();
}
const crateCalm = () => document.body.classList.contains('still') || matchMedia('(prefers-reduced-motion: reduce)').matches;
function markCrateTab() {                                      // the tab of the group at the top of the list is marked
  const list = $('clips'), y = list.scrollTop + 24;
  let cur = null;
  for (const b of $('crateTabs').children) if (b._h.offsetTop - list.offsetTop <= y) cur = b;
  for (const b of $('crateTabs').children) b.setAttribute('aria-current', String(b === (cur || $('crateTabs').firstChild)));
}
function openCrate(open) {
  const c = $('crate');
  if (open === !c.hidden) return;
  c.hidden = !open;
  $('btnCrate').setAttribute('aria-expanded', String(open));
  document.body.classList.toggle('crateOpen', open);
  if (open) {
    openOwn(false);
    $('viewMenu').hidden = true; $('btnView').setAttribute('aria-expanded', 'false');
    const list = $('clips'), cur = list.querySelector('.clip[aria-current="true"]');
    if (cur) list.scrollTop = cur.offsetTop - list.offsetTop - list.clientHeight / 2 + cur.offsetHeight / 2;
    markCrateTab();
    (cur || list.querySelector('.clip')).focus({ preventScroll: true });
  } else if (document.activeElement && c.contains(document.activeElement)) $('btnCrate').focus({ preventScroll: true });
}

// ---------- panels ----------
function renderClipList() {
  const el = $('clips');
  let cat = null;
  el.appendChild(Object.assign(document.createElement('h2'), { textContent: 'Live' }));
  const lb = document.createElement('button');
  lb.type = 'button'; lb.className = 'clip liveEntry'; lb.dataset.id = 'live';
  lb.innerHTML = '<span class="t"><b>Show it something yourself</b><span>Webcam, a video, a browser tab, or a pad</span></span><span class="s">LIVE</span>';
  lb.onclick = enterLive;
  el.appendChild(lb);
  for (const c of S.clips) {
    if (c.category !== cat) { cat = c.category; el.appendChild(Object.assign(document.createElement('h2'), { textContent: cat })); }
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'clip'; b.dataset.id = c.id; b.dataset.cat = cat.split(' ')[0].toLowerCase();
    b.innerHTML = `<span class="t"><b></b><span></span></span><span class="s"></span>`;
    b.querySelector('b').textContent = c.title;
    b.querySelector('.t span').textContent = c.blurb;
    b.querySelector('.s').textContent = c.score; b.querySelector('.s').dataset.score = c.score;
    b.title = `Fly Score ${c.score} (provisional)`;
    b.onclick = () => { tourEnd(); selectClip(c.id); };
    el.appendChild(b);
  }
  renderCrateTabs();
}

function renderRegions() {
  $('regions').innerHTML = REGION_ROWS.map((g) =>
    `<div class="row" style="--c:${css(COLOR[g])}"><span><i class="dot"></i>${LABEL[g]}</span><span class="v" id="v_${g}"></span>
     <span class="bar"><i id="b_${g}"></i></span></div>`).join('');
}

// The score number and its ring. A new clip counts up to its score; live updates are set directly.
let scoreTween = 0;
function setScore(n, grade, animate) {
  const num = $('scoreNum'), v = Number(n) || 0;
  $('scoreGrade').textContent = grade;
  $('readout').style.setProperty('--score', String(Math.max(0, Math.min(100, v))));
  cancelAnimationFrame(scoreTween); clearTimeout(setScore.done);
  const calm = document.body.classList.contains('still') || matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (!animate || calm || !Number.isFinite(Number(n))) { num.textContent = n; return; }
  const t0 = performance.now(), dur = 700;
  const step = (now) => {
    const k = Math.min(1, (now - t0) / dur), e = 1 - Math.pow(1 - k, 3);
    num.textContent = k < 1 ? String(Math.round(v * e)) : String(n);
    if (k < 1) scoreTween = requestAnimationFrame(step);
  };
  scoreTween = requestAnimationFrame(step);
  clearTimeout(setScore.done);
  setScore.done = setTimeout(() => { cancelAnimationFrame(scoreTween); num.textContent = n; }, dur + 80);   // ends on the exact value even if frames are slow
}

function renderScore(d) {
  const s = d.score;
  setScore(s.score, s.grade, true);
  const parts = [['Visual drive', s.visualDrive, 30], ['Escape', s.escape, 30], ['Motor', s.motor, 25]];
  $('scoreParts').innerHTML = parts.map(([name, v, max]) =>
    `<div class="row"><span>${name}</span><span class="v">${v.toFixed(1)} / ${max}</span>
     <span class="bar"><i style="width:${Math.min(100, v / max * 100)}%"></i></span></div>`).join('') +
    `<p class="fine">Novelty: not available. The mushroom body stays silent for visual input in this model.</p>`;
}

const lerp = (arr, x) => {
  const i = Math.max(0, Math.min(arr.length - 1, Math.floor(x))), j = Math.min(arr.length - 1, i + 1);
  return arr[i] + (arr[j] - arr[i]) * Math.max(0, Math.min(1, x - i));
};

function updateHud(dt) {
  const d = S.clip;
  if (!d) return;
  const x = S.t * 1000 / d.binMs;
  for (const g of REGION_ROWS) {
    const r = d.regions[g];
    $(`b_${g}`).style.width = `${lerp(r.level, x) * 100}%`;
    const hz = lerp(r.rateHz, x);
    $(`v_${g}`).textContent = r.noiseRefHz === 0 && hz === 0 ? 'silent' : `${hz < 10 ? hz.toFixed(1) : hz.toFixed(0)} Hz`;
  }
  $('time').textContent = `${S.t.toFixed(1)} / ${d.score.duration.toFixed(1)} s`;
  S.gfSmooth += (lerp(d.regions.giant.level, x) - S.gfSmooth) * (1 - Math.exp(-dt / 0.15));
  $('vignette').style.opacity = (S.gfSmooth * 0.55).toFixed(3);
}

// ---------- timeline ----------
const tl = $('timeline'), tctx = tl.getContext('2d');
let tlBase = null;
const LANES = [
  { label: 'Video input: motion', color: [0.78, 0.82, 0.88], get: (d) => features(d).motion.map((v) => v / S.inputScale.motion) },
  { label: 'Video input: looming', color: [0.78, 0.82, 0.88], get: (d) => features(d).loom.map((v) => v / S.inputScale.loom) },
  { label: 'Optic lobes', color: COLOR.opticL, get: (d) => d.regions.opticL.level.map((v, i) => (v + d.regions.opticR.level[i]) / 2) },
  { label: 'Descending neurons', color: COLOR.descending, get: (d) => d.regions.descending.level },
  { label: 'Giant fiber (escape)', color: COLOR.giant, get: (d) => d.regions.giant.level },
];

const detailed = () => document.body.classList.contains('lanes');
// The timeline is painted twice, dim and lit; the lit copy is revealed up to the playhead, so what has played glows.
let tlDim = null, tlLit = null;
const gutter = (w) => (w < 520 ? 0 : 138);                  // room for lane labels on the left
function paintLanes(c, w, h, lanes, series, lit, events, dur) {
  const x0 = gutter(w), pw = w - x0, lh = h / lanes.length;
  c.clearRect(0, 0, w, h);
  c.font = '600 10px ui-sans-serif, system-ui, sans-serif'; c.textBaseline = 'middle';
  lanes.forEach((lane, k) => {
    const y0 = k * lh, base = y0 + lh - 3, amp = lh - 10, v = series[k], n = v.length;
    const rgb = lane.color.map((x) => Math.round(x * 255)).join(',');
    const ink = lane.color.map((x) => Math.round(x * 255 * 0.55)).join(',');   // darker shade, readable on the white card
    if (x0) { c.fillStyle = lit ? '#15131c' : 'rgba(21,19,28,0.45)'; c.fillText(lane.label.toUpperCase(), 2, y0 + lh / 2 + 1); }
    c.fillStyle = 'rgba(21,19,28,0.12)';
    for (let dx = x0; dx < x0 + pw; dx += 6) c.fillRect(dx, base, 1.5, 1);
    const px = (q) => x0 + (q + 0.5) / n * pw, py = (q) => base - Math.max(0, Math.min(1, v[q])) * amp;
    const curve = () => {                                    // smooth line through the 100 ms bins
      c.lineTo(x0, py(0));
      for (let q = 0; q < n - 1; q++) c.quadraticCurveTo(px(q), py(q), (px(q) + px(q + 1)) / 2, (py(q) + py(q + 1)) / 2);
      c.lineTo(x0 + pw, py(n - 1));
    };
    c.beginPath(); c.moveTo(x0, base); curve(); c.lineTo(x0 + pw, base); c.closePath();
    const g = c.createLinearGradient(0, y0, 0, base);
    g.addColorStop(0, `rgba(${ink},${lit ? 0.5 : 0.14})`); g.addColorStop(1, `rgba(${ink},${lit ? 0.05 : 0.02})`);
    c.fillStyle = g; c.fill();
    c.beginPath(); c.moveTo(x0, py(0)); curve();
    c.strokeStyle = `rgba(${ink},${lit ? 1 : 0.35})`; c.lineWidth = lit ? 2 : 1.5;
    c.stroke();
  });
  c.fillStyle = 'rgba(21,19,28,0.22)';
  for (let sec = 0; sec <= dur + 1e-6; sec++) c.fillRect(x0 + sec / dur * pw, h - 3, 1, 3);       // one tick per second
  for (const e of events) {                                  // escape bursts: a faint line and a glowing dot
    const x = x0 + e.t / dur * pw;
    c.fillStyle = `rgba(255,61,107,${lit ? 0.45 : 0.22})`; c.fillRect(x - 0.5, 0, 1, h);
    c.fillStyle = lit ? '#ff3d6b' : 'rgba(255,61,107,0.5)';
    c.beginPath(); c.arc(x, 5, lit ? 4.5 : 3.5, 0, 6.2832); c.fill();
    if (lit) { c.strokeStyle = '#fff'; c.lineWidth = 1.5; c.stroke(); }
  }
}
function renderTimelineBase() {
  const d = S.clip;
  if (!d) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2), w = tl.clientWidth, h = tl.clientHeight;
  tl.width = w * dpr; tl.height = h * dpr;
  const lanes = detailed() ? LANES : [LANES[2], LANES[4]];      // compact: optic lobes and the escape neuron
  const series = lanes.map((l) => l.get(d));
  [tlDim, tlLit] = [false, true].map((lit) => {
    const cv = document.createElement('canvas');
    cv.width = tl.width; cv.height = tl.height;
    const c = cv.getContext('2d');
    c.scale(dpr, dpr);
    paintLanes(c, w, h, lanes, series, lit, d.escapeEvents, d.score.duration);
    return cv;
  });
}

function drawTimeline() {
  if (!tlDim || !S.clip) return;
  const dpr = tl.width / tl.clientWidth, w = tl.clientWidth, h = tl.clientHeight, x0 = gutter(w);
  const x = x0 + S.t / S.clip.score.duration * (w - x0);
  tctx.setTransform(1, 0, 0, 1, 0, 0);
  tctx.clearRect(0, 0, tl.width, tl.height);
  tctx.drawImage(tlDim, 0, 0);
  const lit = Math.max(1, Math.round(x * dpr));
  tctx.drawImage(tlLit, 0, 0, lit, tl.height, 0, 0, lit, tl.height);       // what has played is lit
  tctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  tctx.fillStyle = '#15131c'; tctx.fillRect(x - 1, 0, 2, h);
  tctx.beginPath(); tctx.arc(x, 6, 6, 0, 6.2832); tctx.fill();
  tctx.fillStyle = '#7381ff'; tctx.beginPath(); tctx.arc(x, 6, 3.5, 0, 6.2832); tctx.fill();
}

function scrub(e) {
  if (S.live) return;
  const r = tl.getBoundingClientRect();
  const g0 = gutter(r.width);
  S.t = Math.max(0, Math.min(0.999, (e.clientX - r.left - g0) / (r.width - g0))) * S.clip.score.duration;
  S.prevT = S.t;
}
tl.addEventListener('pointerdown', (e) => { tl.setPointerCapture(e.pointerId); scrub(e); });
tl.addEventListener('pointermove', (e) => { if (e.buttons) scrub(e); });

// ---------- controls ----------
function setPlaying(p) { S.playing = p; const b = $('btnPlay'); b.textContent = p ? 'Pause' : 'Play'; b.dataset.state = p ? 'playing' : 'paused'; document.body.classList.toggle('playing', p); }
$('btnPlay').onclick = () => setPlaying(!S.playing);
document.body.classList.toggle('playing', S.playing);   // the record in the dock spins while playing
$('speed').onchange = (e) => { S.speed = Number(e.target.value); };
$('chkSlow').onchange = (e) => { S.slowEscapes = e.target.checked; };
$('btnCard').onclick = saveCard;
$('btnMore').onclick = () => { const open = $('readout').classList.toggle('open'); $('btnMore').textContent = open ? 'Less' : 'More'; $('btnMore').setAttribute('aria-expanded', String(open)); };
$('btnLanes').onclick = () => { const on = document.body.classList.toggle('lanes'); $('btnLanes').setAttribute('aria-pressed', String(on)); if (!S.live) renderTimelineBase(); };
$('btnCrate').onclick = () => openCrate($('crate').hidden);
$('crateClose').onclick = () => openCrate(false);
$('clips').addEventListener('click', (e) => { if (e.target.closest('.clip')) openCrate(false); });
$('clips').addEventListener('scroll', markCrateTab, { passive: true });
document.addEventListener('pointerdown', (e) => { const c = $('crate'); if (!c.hidden && !c.contains(e.target) && !$('btnCrate').contains(e.target)) openCrate(false); });
$('btnView').onclick = (e) => { e.stopPropagation(); openOwn(false); const m = $('viewMenu'); m.hidden = !m.hidden; $('btnView').setAttribute('aria-expanded', String(!m.hidden)); };
document.addEventListener('pointerdown', (e) => { const m = $('viewMenu'); if (!m.hidden && !m.contains(e.target) && e.target !== $('btnView')) { m.hidden = true; $('btnView').setAttribute('aria-expanded', 'false'); } });
// "Show it your own": one button in the dock, a menu of the four inputs. Picking one enters live mode with that input.
function openOwn(open) {
  const m = $('ownMenu'), b = $('btnOwn');
  if (open === !m.hidden) return;
  if (open) {
    openCrate(false); $('viewMenu').hidden = true; $('btnView').setAttribute('aria-expanded', 'false');
    const md = navigator.mediaDevices;                       // phones and plain-http pages cannot offer the camera or a tab
    m.querySelector('[data-src="camera"]').hidden = !(md && md.getUserMedia);
    m.querySelector('[data-src="screen"]').hidden = !(md && md.getDisplayMedia);
    const cur = S.live ? S.live.source : null;
    for (const it of m.querySelectorAll('[data-src]')) it.setAttribute('aria-checked', String(it.dataset.src === cur));
    m.hidden = false;
    const r = b.getBoundingClientRect(), w = m.offsetWidth;
    m.style.left = Math.max(12, Math.min(innerWidth - w - 12, r.left + r.width / 2 - w / 2)) + 'px';
    m.style.bottom = (innerHeight - r.top + 10) + 'px';
    m.querySelector('[data-src]:not([hidden])').focus({ preventScroll: true });
  } else { const had = m.contains(document.activeElement); m.hidden = true; if (had) b.focus({ preventScroll: true }); }
  b.setAttribute('aria-expanded', String(open));
}
$('btnOwn').onclick = (e) => { e.stopPropagation(); openOwn($('ownMenu').hidden); };
$('ownMenu').addEventListener('click', (e) => {
  const it = e.target.closest('[data-src]');
  if (!it) return;
  openOwn(false);
  if (it.dataset.src === 'file') { $('fileInput').click(); return; }     // live mode starts once a file is chosen
  enterLive(); setLiveSource(it.dataset.src);
});
$('ownMenu').addEventListener('keydown', (e) => {
  if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
  e.preventDefault(); e.stopPropagation();
  const its = [...$('ownMenu').querySelectorAll('[data-src]:not([hidden])')], i = its.indexOf(document.activeElement);
  its[(i + (e.key === 'ArrowDown' ? 1 : -1) + its.length) % its.length].focus();
});
document.addEventListener('pointerdown', (e) => { const m = $('ownMenu'); if (!m.hidden && !m.contains(e.target) && !$('btnOwn').contains(e.target)) openOwn(false); });
window.addEventListener('keydown', (e) => { if (e.key === 'Escape') openOwn(false); });
window.addEventListener('resize', () => openOwn(false));
$('chkRotate').onchange = (e) => { S.rotate = e.target.checked; };
$('chkDriven').onchange = (e) => { S.showDriven = e.target.checked ? 1 : 0; };
$('btnAbout').onclick = () => $('about').showModal();
const closeWelcome = () => { $('welcome').hidden = true; };
$('welcomeClose').onclick = closeWelcome;
$('welcomeTour').onclick = () => { closeWelcome(); tourGo(0); };
$('welcomeLive').onclick = () => { closeWelcome(); enterLive(); };
$('srcPad').onclick = () => setLiveSource('pad');
$('srcCam').onclick = () => setLiveSource('camera');
$('srcFile').onclick = () => $('fileInput').click();
$('srcScreen').onclick = () => setLiveSource('screen');
$('fileInput').onchange = (e) => { showVideoFile(e.target.files[0]); e.target.value = ''; };
let dragDepth = 0;                                           // drop a video anywhere on the page
window.addEventListener('dragenter', (e) => { if ([...e.dataTransfer.types].includes('Files')) { dragDepth++; document.body.classList.add('dropping'); } });
window.addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; document.body.classList.remove('dropping'); } });
window.addEventListener('dragover', (e) => e.preventDefault());
window.addEventListener('drop', (e) => { e.preventDefault(); dragDepth = 0; document.body.classList.remove('dropping'); showVideoFile(e.dataTransfer.files[0]); });
$('padThrow').onclick = () => S.liveObj.padAnimate('throw');
$('padSweep').onclick = () => S.liveObj.padAnimate('sweep');
$('padGame').onclick = () => setGame(!GAME.on);
$('btnRecord').onclick = () => { const title = window.prompt('Name this recording (for example the video\'s title):', ''); if (title && title.trim()) recordLive(title.trim()); };
for (const [id, key] of [['senseSugar', 'sugar'], ['senseBitter', 'bitter'], ['senseTouch', 'touch']]) {
  $(id).onclick = () => { const s = S.liveObj.senses; s[key] = !s[key]; $(id).setAttribute('aria-pressed', String(s[key])); };
}
$('chkShapes').onchange = (e) => { S.showShapes = e.target.checked; };
$('chkSound').onchange = (e) => setSound(e.target.checked);
$('btnTour').onclick = () => tourGo(0);
$('tourNext').onclick = () => tour && tourGo(tour.i + 1);
$('tourExit').onclick = tourEnd;
const toggleClean = () => document.body.classList.toggle('clean');
$('btnClean').onclick = toggleClean;
window.addEventListener('keydown', (e) => {
  if (e.target.matches('input, select, textarea') || $('about').open) return;
  if (e.key === 'Escape' && !$('crate').hidden) { openCrate(false); return; }
  if (!$('crate').hidden) return;                            // keys belong to the list while it is open
  if (e.code === 'Space') { e.preventDefault(); setPlaying(!S.playing); }
  if (e.key === 'h' || e.key === 'H') toggleClean();
});
if (new URLSearchParams(location.search).has('clean')) toggleClean();   // e.g. /?clean#wardogs_fps
window.addEventListener('resize', () => { if (!S.live) renderTimelineBase(); });
window.addEventListener('hashchange', () => { const id = location.hash.slice(1); if (id === 'live') enterLive(); else if (S.clip && (S.live || id !== S.clip.clip)) selectClip(id); });

let lastPt = null;
canvas.addEventListener('pointerdown', (e) => { canvas.setPointerCapture(e.pointerId); lastPt = [e.clientX, e.clientY]; });
canvas.addEventListener('pointermove', (e) => {
  if (!lastPt || !e.buttons) return;
  S.yaw -= (e.clientX - lastPt[0]) * 0.006;
  S.pitch = Math.max(-1.3, Math.min(1.3, S.pitch + (e.clientY - lastPt[1]) * 0.006));
  lastPt = [e.clientX, e.clientY];
});
canvas.addEventListener('pointerup', () => { lastPt = null; });
canvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  S.dist = Math.max(1.4, Math.min(8, S.dist * Math.exp(e.deltaY * 0.001)));
}, { passive: false });

// ---------- main loop ----------
let last = performance.now();
function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000);
  last = now;
  const d = S.clip;
  if (S.live) { S.live.update(dt); stepLive(dt); }
  else if (d && S.playing && S.spikes[d.clip]) {
    S.prevT = S.t;
    S.eff = S.speed * (S.slowEscapes && now < FX.slowUntil ? 0.25 : 1);   // brief slow motion at an escape
    S.t += dt * S.eff;
    for (const e of d.escapeEvents) if (S.prevT <= e.t && e.t < S.t) escapeOnset(now);
    playSpikes(S.prevT, S.t);
    if (S.t >= d.score.duration) { S.t = 0; S.prevT = -1; FX.count = 0; }      // loop
  }
  if (S.rotate && !lastPt) S.sway += dt;
  if (!S.live) stepActivity(dt);
  draw();
  if (S.live) { updateHudLive(dt, now); updateGame(now); drawTimelineLive(); drawFacets(S.live.grid, 0, 255); drawGameGuide(); }
  else {
    if (now > GAME.toastUntil) $('toast').classList.remove('show');
    updateHud(dt); drawTimeline(); drawEye(); if (d) updateEscape(dt, now, lerp(d.regions.giant.rateHz, S.t * 1000 / d.binMs)); }
  if (tour && now > tour.until) tourGo(tour.i + 1);
  requestAnimationFrame(frame);
}

async function main() {
  await loadBrain();
  await loadShapes();
  renderClipList();
  renderRegions();
  // No clip in the link: open on the approaching disc, the clearest thing this project shows, with a short prompt.
  const first = !location.hash && S.docs.test_loom_dark;
  const startId = first ? 'test_loom_dark' : location.hash.slice(1);
  await selectClip(startId);
  if (first && !new URLSearchParams(location.search).has('t')) { S.t = 0.3; S.prevT = 0.3; $('welcome').hidden = false; }
  if (startId === 'live') enterLive();
  const q = new URLSearchParams(location.search);
  if (q.has('t')) {                                       // e.g. /?t=6.6#wardogs_fps opens paused at 6.6 s
    document.body.classList.add('still');                 // no fades, so a screenshot shows the final state
    const t1 = Math.max(0, Math.min(S.clip.score.duration - 0.01, Number(q.get('t')) || 0));
    setPlaying(false);
    for (S.t = Math.max(0, t1 - 0.6); S.t < t1; S.t += 1 / 60) stepActivity(1 / 60);   // same glow as in playback
    S.t = S.prevT = t1;
    S.gfSmooth = lerp(S.clip.regions.giant.level, t1 * 1000 / S.clip.binMs);
    if (q.has('dist')) S.dist = Number(q.get('dist')) || S.dist;
    drawEye();
    if (q.has('sway')) S.sway = Number(q.get('sway')) || 0;                           // camera phase, for frame-by-frame capture
  }
  $('loading').classList.add('done'); document.body.classList.add('ready');   // starts the entrance animations (style.css)
  window.S = S; S.hdr = hdr; S.makeCard = makeCard; S.recordLive = recordLive;                                          // handy for debugging in the console
  requestAnimationFrame(frame);
}
main().catch((err) => { $('loading').textContent = `Could not load the viewer data: ${err.message}`; console.error(err); });

// ---- quality of life: saved preferences, keyboard, timeline time label, view reset ----
// Preferences (speed, slow at escapes, rotate, timeline details, score details) are kept in this browser only.
const PREFS_KEY = 'flyreact.prefs';
function savePrefs() {
  try {
    localStorage.setItem(PREFS_KEY, JSON.stringify({ speed: $('speed').value, slow: $('chkSlow').checked, rotate: $('chkRotate').checked,
      lanes: document.body.classList.contains('lanes'), more: $('readout').classList.contains('open') }));
  } catch { /* storage unavailable */ }
}
(function loadPrefs() {
  let p = null;
  try { p = JSON.parse(localStorage.getItem(PREFS_KEY) || 'null'); } catch { /* ignore */ }
  const fire = (el) => el.dispatchEvent(new Event('change'));
  if (p && typeof p === 'object') {
    if ([...$('speed').options].some((o) => o.value === p.speed)) { $('speed').value = p.speed; fire($('speed')); }
    if (typeof p.slow === 'boolean') { $('chkSlow').checked = p.slow; fire($('chkSlow')); }
    if (typeof p.rotate === 'boolean') { $('chkRotate').checked = p.rotate; fire($('chkRotate')); }
    if (p.lanes === true && !document.body.classList.contains('lanes')) $('btnLanes').click();
    if (p.more === true && !$('readout').classList.contains('open')) $('btnMore').click();
  }
  for (const id of ['speed', 'chkSlow', 'chkRotate']) $(id).addEventListener('change', savePrefs);
  for (const id of ['btnLanes', 'btnMore']) $(id).addEventListener('click', savePrefs);
})();

// Keyboard: arrows step through time and clips, ? opens the menu that lists the shortcuts.
window.addEventListener('keydown', (e) => {
  if ((e.target.matches && e.target.matches('input, select, textarea')) || $('about').open || !$('crate').hidden || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === '?') { $('btnView').click(); return; }
  if (S.live || !S.clip) return;
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    e.preventDefault();
    const step = (e.shiftKey ? 2 : 0.5) * (e.key === 'ArrowLeft' ? -1 : 1);
    S.t = Math.max(0, Math.min(S.clip.score.duration * 0.999, S.t + step)); S.prevT = S.t;
  } else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
    e.preventDefault();
    const ids = S.clips.map((c) => c.id), i = ids.indexOf(S.clip.clip.split('__')[0]);
    location.hash = ids[(i + (e.key === 'ArrowDown' ? 1 : -1) + ids.length) % ids.length];
  }
});

// Timeline: a small label shows the time under the pointer.
const tlTip = document.createElement('div'); tlTip.id = 'tlTip'; tlTip.hidden = true; document.body.append(tlTip);
tl.addEventListener('pointermove', (e) => {
  if (S.live || !S.clip) { tlTip.hidden = true; return; }
  const r = tl.getBoundingClientRect(), g0 = gutter(r.width), x = e.clientX - r.left - g0;
  if (x < 0) { tlTip.hidden = true; return; }
  tlTip.textContent = (Math.min(1, x / (r.width - g0)) * S.clip.score.duration).toFixed(1) + ' s';
  tlTip.style.left = e.clientX + 'px'; tlTip.style.top = (r.top - 6) + 'px'; tlTip.hidden = false;
});
tl.addEventListener('pointerleave', () => { tlTip.hidden = true; });

// Double-click the brain: glide back to the starting view.
const HOME_VIEW = { pitch: S.pitch, dist: S.dist };
canvas.addEventListener('dblclick', () => {
  const from = { yaw: S.yaw, pitch: S.pitch, dist: S.dist }, t0 = performance.now();
  const yawTo = Math.round(from.yaw / (2 * Math.PI)) * 2 * Math.PI;          // nearest front-facing turn
  const calm = document.body.classList.contains('still');
  const step = (now) => {
    const k = calm ? 1 : Math.min(1, (now - t0) / 450), e = 1 - Math.pow(1 - k, 3);
    S.yaw = from.yaw + (yawTo - from.yaw) * e; S.pitch = from.pitch + (HOME_VIEW.pitch - from.pitch) * e; S.dist = from.dist + (HOME_VIEW.dist - from.dist) * e;
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
});


// ---- clip thumbnails and the hover preview ----
// Each clip chip gets a small picture: one frame of what the eye model receives (where that is stored), otherwise a
// "response fingerprint" drawn from the simulated activity. Pointing at a clip shows a preview card in the left column.
// For games no image derived from the footage is stored, so their preview is built from simulated activity only.
const eyeLoads = {};
function ensureEye(id) {                                   // shares the cache used by the "What the eye receives" card
  const d = S.docs[id];
  if (!d || !d.eye) return Promise.resolve(null);
  if (S.eye[id]) return Promise.resolve(S.eye[id]);
  return eyeLoads[id] || (eyeLoads[id] = fetch(`data/clips/${id}.eye.bin`).then((r) => r.arrayBuffer()).then((b) => (S.eye[id] = S.eye[id] || new Uint8Array(b))));
}
const peakFrame = (d) => Math.max(0, Math.min(d.eye.n - 1, Math.round((d.score.peakTime || 0) * d.eye.fps)));
function drawFingerprint(cv, d, { dark = true, pad = 3 } = {}) {
  const c = cv.getContext('2d'), w = cv.width, h = cv.height, n = d.nBins, R = d.regions;
  c.clearRect(0, 0, w, h);
  if (dark) { c.fillStyle = '#15131c'; c.fillRect(0, 0, w, h); }
  const X = (i) => pad + (w - 2 * pad) * i / Math.max(1, n - 1), Y = (v) => h - pad - (h - 2 * pad) * Math.max(0, Math.min(1, v));
  const optic = R.opticL.level.map((v, i) => (v + R.opticR.level[i]) / 2), giant = R.giant.level;
  c.beginPath(); c.moveTo(X(0), h - pad); giant.forEach((v, i) => c.lineTo(X(i), Y(v))); c.lineTo(X(n - 1), h - pad); c.closePath();
  c.fillStyle = dark ? 'rgba(255,95,149,0.85)' : 'rgba(255,61,107,0.7)'; c.fill();
  c.beginPath(); optic.forEach((v, i) => (i ? c.lineTo(X(i), Y(v)) : c.moveTo(X(i), Y(v))));
  c.strokeStyle = dark ? 'rgba(160,215,255,0.95)' : '#3a6f8f'; c.lineWidth = Math.max(1.5, h / 26); c.lineJoin = 'round'; c.stroke();
  if (!dark) { c.fillStyle = '#ff3d6b'; for (const e of d.escapeEvents || []) { c.beginPath(); c.arc(X(e.t * 1000 / d.binMs), pad + 2, 2.5, 0, 6.2832); c.fill(); } }
}
const eyeScratch = document.createElement('canvas'); eyeScratch.width = 40; eyeScratch.height = 30;
function drawEyeThumb(cv, px, off) {                       // 40 x 30 brightness values, smoothed up to the thumbnail size
  const sc = eyeScratch.getContext('2d'), im = sc.createImageData(40, 30);
  for (let i = 0; i < 1200; i++) { const v = px[off + i]; im.data[i * 4] = v * 0.86; im.data[i * 4 + 1] = v * 0.95; im.data[i * 4 + 2] = v; im.data[i * 4 + 3] = 255; }
  sc.putImageData(im, 0, 0);
  const c = cv.getContext('2d'); c.imageSmoothingEnabled = true; c.drawImage(eyeScratch, 0, 0, cv.width, cv.height);
}
function drawThumb(b) {
  const d = S.docs[b.dataset.id], cv = b.querySelector('.th');
  if (!d || !cv) return;
  if (d.eye && S.eye[d.clip]) { drawEyeThumb(cv, S.eye[d.clip], peakFrame(d) * 1200); cv.dataset.kind = 'eye'; }
  else { drawFingerprint(cv, d); cv.dataset.kind = 'print'; }
}
let eyeThumbsStarted = false;
async function loadEyeThumbs() {                           // once, the first time the list is on screen
  if (eyeThumbsStarted) return; eyeThumbsStarted = true;
  for (const b of $('clips').querySelectorAll('.clip[data-id]')) {
    const d = S.docs[b.dataset.id];
    if (d && d.eye) { try { await ensureEye(d.clip); drawThumb(b); } catch { /* keep the fingerprint */ } }
  }
}
function decorateClips() {
  const list = $('clips');
  for (const b of list.querySelectorAll('.clip[data-id]:not(.liveEntry)')) {
    if (b.querySelector('.th') || !S.docs[b.dataset.id]) continue;
    const cv = Object.assign(document.createElement('canvas'), { className: 'th', width: 88, height: 66 });
    cv.setAttribute('aria-hidden', 'true'); b.prepend(cv); drawThumb(b);
  }
  if (list.getClientRects().length && list.querySelector('.th')) loadEyeThumbs();
}
new MutationObserver(decorateClips).observe($('clips'), { childList: true });
new MutationObserver(decorateClips).observe(document.body, { attributes: true, attributeFilter: ['class'] });   // list shown or moved
decorateClips();

const PEEK_WIDE = matchMedia('(min-width: 1240px) and (min-aspect-ratio: 5/4)');
const peek = document.createElement('aside');
peek.id = 'peek'; peek.className = 'panel'; peek.hidden = true; peek.setAttribute('aria-hidden', 'true');
peek.innerHTML = '<div class="eyebrow">Preview</div><div class="peekRow"><canvas id="peekMedia" width="320" height="240"></canvas>' +
  '<div class="peekText"><b id="peekTitle"></b><span id="peekBlurb"></span><span class="peekMeta"><span class="s" id="peekScore"></span><span id="peekFacts"></span></span></div></div>' +
  '<canvas id="peekPrint" width="600" height="76"></canvas><p class="fine" id="peekNote"></p>';
document.body.append(peek);
const PEEK = { id: null, raf: 0, timer: 0 };
function drawPeekFacets(px, off) {                         // same facet look as the eye card
  const cv = $('peekMedia'), c = cv.getContext('2d'), w = 40, h = 30, cell = cv.width / (w + 0.5), r = cell * 0.46;
  c.fillStyle = '#0f0e17'; c.fillRect(0, 0, cv.width, cv.height);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const v = px[off + y * w + x];
    c.fillStyle = `rgb(${v * 0.86 | 0},${v * 0.95 | 0},${v})`;
    c.beginPath(); c.arc((x + 0.5 + (y % 2) * 0.5) * cell, (y + 0.5) * cell + 1, r, 0, 6.2832); c.fill();
  }
}
function drawPeekBrain(d) {                                // every neuron that fired around the peak, seen from the front
  const cv = $('peekMedia'), c = cv.getContext('2d'), sp = S.spikes[d.clip];
  c.globalCompositeOperation = 'source-over'; c.fillStyle = '#06060b'; c.fillRect(0, 0, cv.width, cv.height);
  if (!sp || !S.pos) return;
  const k = cv.width * 0.47, cx = cv.width / 2, cy = cv.height / 2;
  c.globalCompositeOperation = 'lighter';
  c.fillStyle = 'rgba(120,130,170,0.16)';
  for (let i = 0; i < S.n; i += 7) c.fillRect(cx + S.pos[i * 3] * k, cy - S.pos[i * 3 + 1] * k, 1, 1);
  const bin = Math.max(0, Math.min(d.nBins - 1, Math.round((d.score.peakTime || 0) * 1000 / d.binMs)));
  const cols = GROUPS.map((g) => { const q = COLOR[g] || [0.6, 0.6, 0.7]; return `rgba(${q[0] * 255 | 0},${q[1] * 255 | 0},${q[2] * 255 | 0},0.3)`; });
  for (let b = Math.max(0, bin - 1); b <= Math.min(d.nBins - 1, bin + 1); b++) {
    const row = b * sp.nActive;
    for (let a = 0; a < sp.nActive; a++) {
      if (!sp.counts[row + a]) continue;
      const i = sp.idx[a];
      c.fillStyle = cols[S.group[i]] || cols[cols.length - 1];
      c.fillRect(cx + S.pos[i * 3] * k - 0.5, cy - S.pos[i * 3 + 1] * k - 0.5, 1.3, 1.3);
    }
  }
  c.globalCompositeOperation = 'source-over';
}
function hidePeek() {
  clearTimeout(PEEK.timer); cancelAnimationFrame(PEEK.raf); PEEK.id = null;
  if (!peek.hidden) { peek.hidden = true; document.body.classList.remove('peeking'); }
}
function showPeek(b) {
  const id = b.dataset.id, d = S.docs[id], meta = S.clips.find((c) => c.id === id);
  if (!d || !meta || !PEEK_WIDE.matches || document.body.classList.contains('clean')) { hidePeek(); return; }
  if (PEEK.id === id && !peek.hidden) return;
  cancelAnimationFrame(PEEK.raf); PEEK.id = id;
  $('peekTitle').textContent = meta.title; $('peekBlurb').textContent = meta.blurb || '';
  $('peekScore').textContent = meta.score;
  const esc = meta.escapeEvents || 0;
  $('peekFacts').textContent = `${meta.grade} · ${esc} escape${esc === 1 ? '' : 's'}`;
  drawFingerprint($('peekPrint'), d, { dark: false, pad: 6 });
  const calm = document.body.classList.contains('still') || matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (d.eye) {
    $('peekNote').textContent = 'What the eye model receives: 40 × 30 grayscale facets.';
    $('peekMedia').getContext('2d').clearRect(0, 0, 320, 240);
    ensureEye(id).then((px) => {
      if (PEEK.id !== id || !px) return;
      const t0 = performance.now();
      const step = (now) => {
        if (PEEK.id !== id) return;
        const f = calm ? peakFrame(d) : Math.floor((now - t0) / 1000 * d.eye.fps) % d.eye.n;
        if (f !== step.last) { step.last = f; drawPeekFacets(px, f * 1200); }
        if (!calm) PEEK.raf = requestAnimationFrame(step);
      };
      step(t0);
    });
  } else {
    $('peekNote').textContent = d.category === 'Games' ? 'Simulated activity at its strongest moment. No picture of the game is stored.'
      : 'Simulated activity at its strongest moment. No picture of the video is stored.';
    drawPeekBrain(d);
    loadSpikes(d).then(() => { if (PEEK.id === id) drawPeekBrain(d); });
  }
  peek.hidden = false; document.body.classList.add('peeking');
}
$('clips').addEventListener('pointerover', (e) => {
  if (e.pointerType && e.pointerType !== 'mouse') return;
  const b = e.target.closest('.clip[data-id]:not(.liveEntry)');
  clearTimeout(PEEK.timer);
  if (b) PEEK.timer = setTimeout(() => showPeek(b), peek.hidden ? 120 : 0); else hidePeek();
});
$('clips').addEventListener('pointerleave', hidePeek);
$('clips').addEventListener('focusin', (e) => { const b = e.target.closest('.clip[data-id]:not(.liveEntry)'); if (b && b.matches(':focus-visible')) showPeek(b); });
$('clips').addEventListener('focusout', hidePeek);
$('clips').addEventListener('click', hidePeek);
window.addEventListener('keydown', (e) => { if (e.key === 'Escape') hidePeek(); });

