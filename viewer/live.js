// Live mode, page side: a stimulus (pad or webcam) -> 40x30 fly-eye grid -> features -> input rates,
// sent to the simulation worker; the worker's spikes come back for display.
import { FlyEyeFeatures, toGrid, FPS } from './live-features.js';

const HIST = 100;                         // rolling history: 100 bins of 100 ms
const WINDOW_FRAMES = 6;                  // features are averaged over 100 ms, like the 100 ms bins of the pipeline

export class Live {
  constructor({ n, group, stage, onStatus, onGfSpike }) {
    this.n = n; this.stage = stage; this.sctx = stage.getContext('2d', { willReadFrequently: true });
    this.onStatus = onStatus; this.onGfSpike = onGfSpike;
    this.target = new Float32Array(n);    // display brightness target per neuron (0-1)
    this.grid = new Float32Array(1200);
    this.rates = new Float32Array(9);     // firing rate per display group, Hz
    this.hist = { motion: new Float32Array(HIST), loom: new Float32Array(HIST), optic: new Float32Array(HIST),
      descending: new Float32Array(HIST), giant: new Float32Array(HIST) };
    this.histAcc = { motion: 0, loom: 0, optic: 0, opticL: 0, opticR: 0, descending: 0, giant: 0, frames: 0, t: 0 };
    this.refs = null; this.resetScore();
    this.speed = 1; this.ready = false; this.running = false; this.escapes = 0; this.gfQuiet = 1; this.simT = 0;
    this.features = new FlyEyeFeatures(); this.recent = []; this.groups = null; this.acc = 0; this.prevGrid = null;
    this.source = 'pad'; this.video = null;
    this.watch = null; this.mn9 = 0; this.touchDn = 0; this.escL = 0; this.escR = 0;
    this.senses = { sugar: false, bitter: false, touch: false };
    this.pad = { x: 160, y: 120, r: 14, down: false, over: false, anim: null, sweepDir: -1 };
    this.lut = Float32Array.from({ length: 256 }, (_, c) => 1 - Math.exp(-c / 3));
    this.worker = new Worker('live-worker.js');
    this.worker.onmessage = (e) => this.onMessage(e.data);
    this.worker.postMessage({ type: 'init', group });
  }

  onMessage(m) {
    if (m.type === 'progress') this.onStatus(m.unpacking ? 'Unpacking 15 million connections…'
      : `Loading the connectome wiring… ${m.total ? Math.round(m.loaded / m.total * 100) + ' %' : (m.loaded / 1e6).toFixed(0) + ' MB'}`);
    else if (m.type === 'ready') { this.groups = m.groups; this.watch = m.watch; this.dtMs = m.dtMs; this.ready = true; this.onStatus(''); if (this.running) this.worker.postMessage({ type: 'start' }); }
    else if (m.type === 'error') this.onStatus(`Live mode could not start: ${m.message}`);
    else if (m.type === 'frame') {
      const c = m.counts, t = this.target, lut = this.lut, k = 0.1 / m.windowS;    // scale to spikes per 100 ms
      for (let i = 0; i < c.length; i++) t[i] = c[i] ? lut[Math.min(255, Math.round(c[i] * k))] : 0;
      if (this.watch) {                                           // named neurons, read straight from the spike counts
        const w = this.watch, hz = (list) => { let s = 0; for (const i of list) s += c[i]; return list.length ? s / list.length / m.windowS : 0; };
        const k2 = 1 - Math.exp(-m.windowS / 0.25);              // smooth over about a quarter second
        this.mn9 += (c[w.mn9] / m.windowS - this.mn9) * k2;
        this.touchDn += (hz(w.touch) - this.touchDn) * k2;
        this.escL += (hz(w.escapeLeft) - this.escL) * k2; this.escR += (hz(w.escapeRight) - this.escR) * k2;
      }
      this.rates = m.rates; this.speed = m.speed; this.simT = m.simT; this.cost = m.cost; this.awake = m.awake;
      this.gfCount = (this.gfCount || 0) + m.gf.length;
      if (this.rec) this.recordFrame(m);
      for (const ts of m.gf) this.onGfSpike(ts);
      const gfHz = m.rates[5];
      if (gfHz >= 20) { if (this.gfQuiet >= 0.5) { this.escapes++; this.escapeNow = true; } this.gfQuiet = 0; } else this.gfQuiet += m.windowS;
      const h = this.histAcc;
      h.optic += (m.rates[0] + m.rates[1]) / 2; h.descending += m.rates[6]; h.giant += m.rates[5]; h.frames++;
      h.opticL += m.rates[0]; h.opticR += m.rates[1];
    }
  }

  // ---- recording: keep the simulated activity of the next N seconds as a clip (never the picture itself) ----
  startRecording(seconds, onDone) {
    this.rec = { want: Math.round(seconds * 10), acc: new Uint8Array(this.n), frames: 0, rates: new Float64Array(9), bins: [], gf: [], t0: null, onDone,
      motion: 0, loom: 0, inputs: [] };
  }
  recordFrame(m) {
    const r = this.rec, c = m.counts;
    if (r.t0 === null) r.t0 = m.simT - m.windowS;
    for (let i = 0; i < c.length; i++) if (c[i]) r.acc[i] = Math.min(255, r.acc[i] + c[i]);
    for (let k = 0; k < 9; k++) r.rates[k] += m.rates[k];
    for (const ts of m.gf) r.gf.push(+(ts - r.t0).toFixed(3));
    if (++r.frames < 2) return;                                  // two 50 ms windows make one 100 ms bin
    const idx = [], cnt = [];
    for (let i = 0; i < r.acc.length; i++) if (r.acc[i]) { idx.push(i); cnt.push(r.acc[i]); }
    r.bins.push({ idx, cnt, rates: Array.from(r.rates, (x) => x / 2) });
    r.inputs.push({ motion: this.lastInput ? this.lastInput.motion : 0, loom: this.lastInput ? this.lastInput.loom : 0 });
    r.acc.fill(0); r.rates.fill(0); r.frames = 0;
    if (r.bins.length >= r.want) { this.rec = null; r.onDone(r); }
  }

  // ---- live Fly Score: the formula of pipeline/export_results.py, as a running average over 100 ms bins ----
  resetScore() { this.sc = { bins: 0, vL: 0, vR: 0, giant: 0, desc: 0, active: 0 }; }
  scoreBin(oL, oR, gf, desc) {
    const r = this.refs, s = this.sc, lvl = (x, ref) => (ref > 0 ? Math.min(1, x / ref) : 0);
    s.bins++; s.vL += lvl(oL, r.opticL); s.vR += lvl(oR, r.opticR); s.giant += lvl(gf, r.giant); s.desc += lvl(desc, r.descending);
    if (gf >= 20) s.active++;
  }
  getScore() {
    const s = this.sc, n = Math.max(1, s.bins), cv = (x) => (1 - Math.exp(-3 * x)) / (1 - Math.exp(-3));
    const visual = 30 * cv((s.vL + s.vR) / 2 / n), escape = 30 * cv(0.5 * s.giant / n + 0.5 * s.active / n), motor = 25 * cv(s.desc / n);
    return { score: Math.round((visual + escape + motor) / 85 * 100), visual, escape, motor, seconds: s.bins / 10 };
  }

  start() { this.running = true; if (this.ready) this.worker.postMessage({ type: 'start' }); }
  stop() { this.running = false; this.worker.postMessage({ type: 'stop' }); this.stopCamera(); }

  async useCamera() {
    this.video = document.createElement('video');
    this.video.muted = true; this.video.playsInline = true;
    this.video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
    await this.video.play();
    this.source = 'camera';
  }
  // A browser tab, window or screen the user picks (for example a video playing on a website). The browser asks
  // which one; the picture is only read here, never recorded or sent anywhere.
  async useScreen() {
    const stream = await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 60 }, audio: false });
    this.stopCamera();
    this.video = document.createElement('video');
    this.video.muted = true; this.video.playsInline = true;
    this.video.srcObject = stream;
    await this.video.play();
    this.source = 'screen';
    stream.getVideoTracks()[0].addEventListener('ended', () => { if (this.source === 'screen') { this.stopCamera(); this.onSourceEnded && this.onSourceEnded(); } });
  }
  // A video file from this computer: played in a hidden <video>, never uploaded.
  async useVideoFile(file) {
    this.stopCamera();
    const v = document.createElement('video');
    v.muted = true; v.loop = true; v.playsInline = true;
    this.fileUrl = URL.createObjectURL(file);
    v.src = this.fileUrl;
    await v.play();
    this.video = v; this.source = 'file'; this.fileName = file.name;
  }
  stopCamera() {
    if (this.video && this.video.srcObject) this.video.srcObject.getTracks().forEach((t) => t.stop());
    if (this.video) this.video.pause();
    if (this.fileUrl) { URL.revokeObjectURL(this.fileUrl); this.fileUrl = null; }
    this.video = null; this.source = 'pad';
  }

  // ---- stimulus pad: a gray screen. The pointer carries a dark disc (hold to make it approach); the two
  // buttons play a fixed stimulus that does not depend on where the pointer is. ----
  padAnimate(kind) {
    if (kind === 'sweep') this.pad.sweepDir = -(this.pad.sweepDir || -1);        // alternate direction
    const left = Math.random() < 0.5;                              // thrown at the left or the right eye
    this.pad.anim = { kind, t: 0, x: (left ? 70 : 250) + (Math.random() - 0.5) * 30, y: 95 + Math.random() * 50 };
  }
  drawPad(dt) {
    const c = this.sctx, p = this.pad;
    c.fillStyle = 'rgb(140,140,140)'; c.fillRect(0, 0, 320, 240);
    c.fillStyle = 'rgb(20,20,20)';
    const disc = (x, y, r) => { c.beginPath(); c.arc(x, y, r, 0, 6.2832); c.fill(); };
    if (p.game) {                                                // game: an object straight ahead; closeness 0 (far) to 1 (touching)
      const cl = Math.max(0, Math.min(1, p.game.closeness));
      disc(160, 120, 6 + 150 * cl * cl);
      return;
    }
    const an = p.anim;
    if (an) {
      an.t += dt;
      if (an.kind === 'throw') {
        // an object approaching at constant speed: its image grows slowly at first, then explosively
        const u = an.t / 1.2;
        if (u < 1) disc(an.x, an.y, 9 / (1 - 0.94 * u));
        else if (an.t > 1.5) p.anim = null;                       // it has passed; brief pause on a blank screen
      } else {
        const u = an.t / 1.2, x = p.sweepDir > 0 ? -40 + 400 * u : 360 - 400 * u;
        c.fillRect(x, 0, 40, 240);                                // a bar crossing sideways
        if (u >= 1) p.anim = null;
      }
      p.r = 14;
      return;
    }
    if (!p.over && !p.down) { p.r = 14; return; }                 // pointer not on the pad: blank screen
    p.r = p.down ? Math.min(170, p.r * (1 + 2.4 * dt)) : Math.max(14, p.r * (1 - 6 * dt));
    disc(p.x, p.y, p.r);
  }

  drawCamera() {
    const v = this.video, c = this.sctx;
    if (!v || !v.videoWidth) return;
    const ar = v.videoWidth / v.videoHeight, t = 320 / 240;       // centre-crop to 4:3, as the pipeline does
    let sw = v.videoWidth, sh = v.videoHeight, sx = 0, sy = 0;
    if (ar > t) { sw = sh * t; sx = (v.videoWidth - sw) / 2; } else { sh = sw / t; sy = (v.videoHeight - sh) / 2; }
    c.imageSmoothingQuality = 'high';
    c.drawImage(v, sx, sy, sw, sh, 0, 0, 320, 240);
  }

  // Call once per animation frame with the elapsed time; runs the eye at a fixed 60 steps per second.
  update(dtFrame) {
    this.acc = Math.min(this.acc + dtFrame, 6 / FPS);            // keeps real time down to 10 frames per second
    while (this.acc >= 1 / FPS) {
      this.acc -= 1 / FPS;
      if (this.source === 'pad') this.drawPad(1 / FPS); else this.drawCamera();
      toGrid(this.sctx.getImageData(0, 0, 320, 240).data, this.grid);
      let motion = 0;
      if (this.prevGrid) for (let i = 0; i < 1200; i++) motion += Math.abs(this.grid[i] - this.prevGrid[i]);
      this.prevGrid = Float32Array.from(this.grid);
      const f = this.features.step(this.grid);
      if (!f || !this.groups) continue;
      this.recent.push(f);
      if (this.recent.length > WINDOW_FRAMES) this.recent.shift();
      const hz = new Float32Array(this.groups.length);
      this.groups.forEach((gr, k) => {
        if (gr.sense) { hz[k] = this.senses[gr.sense] ? gr.maxHz : 0; return; }   // taste and touch: on or off
        let x = 0;
        for (const r of this.recent) x += r[gr.feature];
        x /= this.recent.length;
        hz[k] = gr.maxHz * x / (x + gr.x50);                       // same curve as pipeline/mapping.json
      });
      this.worker.postMessage({ type: 'rates', hz });
      const h = this.histAcc;
      this.lastInput = { motion: motion / 1200, loom: f.expandL + f.expandR + f.expandOffL + f.expandOffR };
      h.motion += motion / 1200; h.loom += f.expandL + f.expandR + f.expandOffL + f.expandOffR; h.t += 1 / FPS; h.n = (h.n || 0) + 1;
      if (h.t >= 0.1) {                                           // close a 100 ms history bin
        const push = (key, val) => { const a = this.hist[key]; a.copyWithin(0, 1); a[HIST - 1] = val; };
        push('motion', h.motion / h.n); push('loom', h.loom / h.n);
        const fr = Math.max(1, h.frames);
        push('optic', h.optic / fr); push('descending', h.descending / fr); push('giant', h.giant / fr);
        if (h.frames && this.refs) this.scoreBin(h.opticL / fr, h.opticR / fr, h.giant / fr, h.descending / fr);
        this.histAcc = { motion: 0, loom: 0, optic: 0, opticL: 0, opticR: 0, descending: 0, giant: 0, frames: 0, t: 0, n: 0 };
      }
    }
  }
}
