// Fly-eye feature extraction for live mode: a JavaScript port of pipeline/extract_features.py
// (FeatureExtractor.step), limited to the features that drive neurons (see pipeline/mapping.json).
// Call step() 60 times per second with a 40x30 luma grid (Float32Array, 0-1, row-major).
export const GRID_W = 40, GRID_H = 30, FPS = 60;
const W = GRID_W, H = GRID_H, HALF = W / 2, N = W * H;
const BG_KEEP = 0.97, HP_TAU = 0.25, LP_TAU = 0.05, ARM = 5, SCALE = 1000;
const PAD = 10, PW = W + 2 * PAD, PH = H + 2 * PAD, OFF = 3;      // looming detector: arm 5, width 5, offset 3

// 320x240 RGBA pixels -> 40x30 luma, averaging each 8x8 block (like an ommatidium pooling light)
export function toGrid(rgba, out = new Float32Array(N)) {
  for (let gy = 0; gy < H; gy++) {
    for (let gx = 0; gx < W; gx++) {
      let s = 0;
      for (let y = gy * 8; y < gy * 8 + 8; y++) {
        for (let x = gx * 8, i = (y * 320 + x) * 4; x < gx * 8 + 8; x++, i += 4) {
          s += 0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2];
        }
      }
      out[gy * W + gx] = s / (64 * 255);
    }
  }
  return out;
}

function boxBlur(src, dst) {            // 5x5 box mean on the padded field, zeros outside
  dst.fill(0);
  for (let y = 2; y < PH - 2; y++) {
    for (let x = 2; x < PW - 2; x++) {
      let s = 0;
      for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) s += src[(y + dy) * PW + x + dx];
      dst[y * PW + x] = s / (ARM * ARM);
    }
  }
}

export class FlyEyeFeatures {
  constructor() {
    this.bg = null; this.hpSlow = null;
    this.lp = { on: new Float32Array(N), off: new Float32Array(N) };
    this.sig = { on: new Float32Array(N), off: new Float32Array(N) };
    this.rx = { on: new Float32Array(N), off: new Float32Array(N) };   // column W-1 unused
    this.ry = { on: new Float32Array(N), off: new Float32Array(N) };   // row H-1 unused
    this.fx = new Float32Array(PW * PH); this.fy = new Float32Array(PW * PH);
    this.bx = new Float32Array(PW * PH); this.by = new Float32Array(PW * PH);
    this.loom = new Float32Array(N);
  }

  emd(cur) {
    const dt = 1 / FPS;
    if (!this.hpSlow) this.hpSlow = Float32Array.from(cur);
    const hs = this.hpSlow, { on, off } = this.sig;
    for (let i = 0; i < N; i++) {
      hs[i] += (dt / HP_TAU) * (cur[i] - hs[i]);
      const hp = cur[i] - hs[i];
      on[i] = hp > 0 ? hp : 0; off[i] = hp < 0 ? -hp : 0;
    }
    for (const ch of ['on', 'off']) {
      const sig = this.sig[ch], d = this.lp[ch], rx = this.rx[ch], ry = this.ry[ch];
      for (let i = 0; i < N; i++) d[i] += (dt / LP_TAU) * (sig[i] - d[i]);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          rx[i] = x < W - 1 ? d[i] * sig[i + 1] - sig[i] * d[i + 1] : 0;      // > 0: rightward
          ry[i] = y < H - 1 ? d[i] * sig[i + W] - sig[i] * d[i + W] : 0;      // > 0: downward
        }
      }
    }
  }

  loomMap(channels) {                    // LPLC2-like: outward motion in four arms at once
    const { fx, fy, bx, by, loom } = this;
    fx.fill(0); fy.fill(0);
    for (const ch of channels) {
      const rx = this.rx[ch], ry = this.ry[ch];
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const p = (y + PAD) * PW + x + PAD, i = y * W + x;
        fx[p] += rx[i] * SCALE; fy[p] += ry[i] * SCALE;
      }
    }
    boxBlur(fx, bx); boxBlur(fy, by);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const p = (y + PAD) * PW + x + PAD;
      const right = Math.max(bx[p + OFF], 0), left = Math.max(-bx[p - OFF], 0);
      const down = Math.max(by[p + OFF * PW], 0), up = Math.max(-by[p - OFF * PW], 0);
      loom[y * W + x] = Math.sqrt(Math.sqrt(right * left) * Math.sqrt(up * down));
    }
    return loom;
  }

  // Returns null for the very first frame (it only initialises state), else the feature values.
  step(cur) {
    if (!this.bg) { this.bg = Float32Array.from(cur); this.emd(cur); return null; }
    const out = {}, bg = this.bg;
    const novOn = [0, 0], novOff = [0, 0];
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const i = y * W + x, s = x < HALF ? 0 : 1, d = cur[i] - bg[i];
      if (d > 0) novOn[s] += d; else novOff[s] -= d;
      bg[i] = bg[i] * BG_KEEP + cur[i] * (1 - BG_KEEP);
    }
    this.emd(cur);
    const sides = ['L', 'R'];
    for (const [ch, name] of [['on', 't4'], ['off', 't5']]) {
      const rx = this.rx[ch], ry = this.ry[ch];
      const prog = [0, 0], regr = [0, 0], up = [0, 0], down = [0, 0];
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const i = y * W + x, s = x < HALF ? 0 : 1;
        if (x < W - 1) { const o = (s === 0 ? -rx[i] : rx[i]) * SCALE; if (o > 0) prog[s] += o; else regr[s] -= o; }
        if (y < H - 1) { const v = ry[i] * SCALE; if (v > 0) down[s] += v; else up[s] -= v; }
      }
      for (let s = 0; s < 2; s++) {
        const nx = H * (s === 0 ? HALF : HALF - 1), ny = (H - 1) * HALF;     // sizes of the Python slices
        out[`${name}prog${sides[s]}`] = prog[s] / nx; out[`${name}regr${sides[s]}`] = regr[s] / nx;
        out[`${name}up${sides[s]}`] = up[s] / ny; out[`${name}down${sides[s]}`] = down[s] / ny;
      }
    }
    for (const [key, chans] of [['expand', ['on', 'off']], ['expandOff', ['off']]]) {
      const m = this.loomMap(chans), sum = [0, 0];
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) sum[x < HALF ? 0 : 1] += m[y * W + x];
      out[`${key}L`] = sum[0] / (H * HALF); out[`${key}R`] = sum[1] / (H * HALF);
    }
    for (let s = 0; s < 2; s++) {
      out[`novOn${sides[s]}`] = novOn[s] / (H * HALF); out[`novOff${sides[s]}`] = novOff[s] / (H * HALF);
    }
    return out;
  }
}
