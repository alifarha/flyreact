// Experiment: the whole-brain model as a plain JavaScript loop (what a browser Web Worker would run).
// Same maths as live_feasibility.py. Data: python pipeline/experiments/live_feasibility.py <clip> --export-csr
// Usage: node pipeline/experiments/live_benchmark.mjs [dt_ms]
import { readFileSync } from 'node:fs';
const dir = new URL('../../results/live/', import.meta.url);
const load = (f, T) => { const b = readFileSync(new URL(f, dir)); return new T(b.buffer, b.byteOffset, b.byteLength / T.BYTES_PER_ELEMENT); };
const indptr = load('indptr.u32', Uint32Array), post = load('post.u32', Uint32Array), w16 = load('w.i16', Int16Array);
const targets = load('targets.u32', Uint32Array), rates = load('rates.f32', Float32Array);
const gf = JSON.parse(readFileSync(new URL('gf.json', dir)));
const n = indptr.length - 1, nT = targets.length, nBins = rates.length / nT;
const dt = Number(process.argv[2] || 0.6);
const V_TH = 7, T_MBR = 20, TAU = 5, T_RFC = 2.2, T_DLY = 1.8, W_SYN = 0.275;
const D = Math.max(1, Math.round(T_DLY / dt)), R = D + 1, rfc = Math.ceil(T_RFC / dt - 1e-9);
const em = Math.exp(-dt / T_MBR), es = Math.exp(-dt / TAU), a = TAU / (TAU - T_MBR);
const wf = Float32Array.from(w16, (x) => x * W_SYN);
const v = new Float32Array(n), g = new Float32Array(n), ring = new Float32Array(R * n);
const ref = new Int32Array(n), driven = new Uint8Array(n), fired = new Uint32Array(n);
for (const t of targets) driven[t] = 1;
const stepsPerBin = Math.round(100 / dt);
let spikes = 0, gfSpikes = 0, step = 0, nFired = 0;
const isGf = new Uint8Array(n); for (const i of gf) isGf[i] = 1;

const t0 = performance.now();
for (let b = 0; b < nBins; b++) {
  const rb = b * nT, pScale = dt / 1000;
  for (let s = 0; s < stepsPerBin; s++, step++) {
    const base = (step % R) * n, wbase = ((step + D) % R) * n;
    nFired = 0;
    for (let i = 0; i < n; i++) {
      const r = ref[i];
      if (r === 0) {
        const gi = g[i] + ring[base + i], ag = a * gi, vi = (v[i] - ag) * em + ag * es;
        if (vi > V_TH) { fired[nFired++] = i; v[i] = 0; g[i] = 0; ref[i] = driven[i] ? 0 : rfc; } else { v[i] = vi; g[i] = gi * es; }
      } else ref[i] = r - 1;
      ring[base + i] = 0;
    }
    for (let k = 0; k < nT; k++) {                 // Poisson-driven neurons
      if (Math.random() < rates[rb + k] * pScale) {
        const i = targets[k];
        if (v[i] !== 0 || g[i] !== 0 || ref[i] !== 0 || true) { v[i] = 0; g[i] = 0; fired[nFired++] = i; }
      }
    }
    for (let f = 0; f < nFired; f++) {
      const i = fired[f];
      spikes++; gfSpikes += isGf[i];
      for (let j = indptr[i], e = indptr[i + 1]; j < e; j++) ring[wbase + post[j]] += wf[j];
    }
  }
}
const wall = (performance.now() - t0) / 1000, simS = nBins / 10;
console.log(`dt ${dt} ms: ${simS} s simulated in ${wall.toFixed(1)} s = ${(wall / simS).toFixed(2)} s per simulated second ` +
  `(${(simS / wall).toFixed(2)}x real time), ${spikes.toLocaleString()} spikes, GF ${gfSpikes}`);
