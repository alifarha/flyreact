// Live mode: the whole-brain model (Shiu et al., FlyWire v783 wiring) running in a Web Worker.
// Same maths as pipeline/experiments/live_feasibility.py, which is checked against the Brian2 results:
//   dv/dt = (-v + g) / t_mbr, dg/dt = -g / tau (v relative to rest; both frozen while refractory);
//   spike if v > v_th, then v = 0, g = 0; a spike adds its weight to g of each target after t_dly;
//   input that arrives while the target is refractory is dropped (as Brian2 does).
// Differences from the reference runs: the time step is 0.6 ms instead of 0.1 ms, and a video-driven neuron
// simply spikes whenever its Poisson input fires.
let P = null, n = 0, nT = 0;
let indptr, post, wf, targets, tgroup, group, isGf;
let v, g, ring, ref, lastFire, fired, counts, driven, awake, list, nAwake = 0, fullMode = false;
let D, R, rfc, em, es, a, dt;
let hz = new Float32Array(24), prob = new Float32Array(24);
let step = 0, simT = 0, wallStart = 0, running = false, windowStart = 0, lost = 0;
let busyMs = 0, busySim = 0;
let gfTimes = [], groupSpikes = new Float64Array(9), groupSize = new Float64Array(9);
const WINDOW = 0.05;                    // seconds of simulated time per message to the page

async function fetchGunzip(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const total = Number(res.headers.get('content-length')) || 0;
  let loaded = 0;
  const counter = new TransformStream({ transform(chunk, c) { loaded += chunk.byteLength; onProgress(loaded, total); c.enqueue(chunk); } });
  return new Response(res.body.pipeThrough(counter).pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}

async function init(msg) {
  P = await (await fetch('data/live/live.json')).json();
  n = P.n; nT = P.nTargets;
  const tb = await (await fetch('data/live/targets.bin')).arrayBuffer();
  targets = new Uint32Array(tb, 0, nT); tgroup = new Uint8Array(tb, nT * 4, nT);
  const buf = await fetchGunzip('data/live/wiring.bin.gz', (l, t) => postMessage({ type: 'progress', loaded: l, total: t }));
  postMessage({ type: 'progress', loaded: 1, total: 1, unpacking: true });
  const nnz = P.nConnections;
  indptr = new Uint32Array(buf, 0, n + 1);
  post = new Uint32Array(buf, (n + 1) * 4, nnz);                 // stored as differences within each row
  const w16 = new Int16Array(buf, (n + 1) * 4 + nnz * 4, nnz);
  wf = new Float32Array(nnz);
  for (let i = 0; i < n; i++) {
    let acc = 0;
    for (let j = indptr[i], e = indptr[i + 1]; j < e; j++) { acc += post[j]; post[j] = acc; }
  }
  for (let j = 0; j < nnz; j++) wf[j] = w16[j] * P.params.wSynMv;

  dt = P.params.dtMs;
  D = Math.max(1, Math.round(P.params.tDlyMs / dt)); R = D + 1;
  rfc = Math.ceil(P.params.tRfcMs / dt - 1e-9);
  em = Math.exp(-dt / P.params.tMbrMs); es = Math.exp(-dt / P.params.tauMs);
  a = P.params.tauMs / (P.params.tauMs - P.params.tMbrMs);
  v = new Float32Array(n); g = new Float32Array(n); ring = new Float32Array(R * n);
  ref = new Int32Array(n); lastFire = new Int32Array(n).fill(-1); fired = new Uint32Array(n + nT);
  counts = new Uint8Array(n); driven = new Uint8Array(n);
  awake = new Uint8Array(n); list = new Int32Array(n);
  for (let k = 0; k < nT; k++) driven[targets[k]] = 1;
  group = msg.group; isGf = new Uint8Array(n);
  for (let i = 0; i < n; i++) { groupSize[group[i]]++; if (group[i] === 5) { isGf[i] = 1; groupSize[6]++; } }
  prob = new Float32Array(P.groups.length);
  postMessage({ type: 'ready', groups: P.groups, watch: P.watch || null, dtMs: dt });
}

function simulate(nSteps) {
  // local constants: the hot loop is several times faster than with module-level variables
  const vth = P.params.vThMv, n_ = n, nT_ = nT, v_ = v, g_ = g, ring_ = ring, ref_ = ref, lastFire_ = lastFire;
  const fired_ = fired, driven_ = driven, counts_ = counts, prob_ = prob, tgroup_ = tgroup, targets_ = targets;
  const indptr_ = indptr, post_ = post, wf_ = wf, group_ = group, isGf_ = isGf, R_ = R, D_ = D, a_ = a, em_ = em, es_ = es, rfc_ = rfc;
  // Two ways to advance one step, with identical results (checked spike for spike):
  //  - quiet brain: update only "awake" neurons, those with any voltage, synaptic drive, refractory time or input on
  //    the way. A neuron at rest with nothing pending stays exactly at rest, so skipping it changes nothing.
  //  - busy brain: update every neuron in a plain loop, which is about twice as fast per neuron.
  // The mode switches by how many neurons are awake. Values below 0.0001 mV count as rest.
  const awake_ = awake, list_ = list, EPS = 1e-4, BUSY = n_ * 0.3, QUIET = n_ * 0.15;
  let na = nAwake, full = fullMode;
  for (let s = 0; s < nSteps; s++, step++) {
    const base = (step % R_) * n_, wbase = ((step + D_) % R_) * n_;
    let nf = 0;
    if (full) {
      for (let i = 0; i < n_; i++) {
        const r = ref_[i];
        if (r === 0) {
          const gi = g_[i] + ring_[base + i], ag = a_ * gi, vi = (v_[i] - ag) * em_ + ag * es_;
          if (vi > vth) { fired_[nf++] = i; lastFire_[i] = step; v_[i] = 0; g_[i] = 0; ref_[i] = driven_[i] ? 0 : rfc_; }
          else { v_[i] = vi; g_[i] = gi * es_; }
        } else ref_[i] = r - 1;
        ring_[base + i] = 0;
      }
    } else {
      for (let q = 0; q < na;) {
        const i = list_[q], r = ref_[i];
        if (r === 0) {
          const gi = g_[i] + ring_[base + i], ag = a_ * gi, vi = (v_[i] - ag) * em_ + ag * es_;
          if (vi > vth) { fired_[nf++] = i; lastFire_[i] = step; v_[i] = 0; g_[i] = 0; ref_[i] = driven_[i] ? 0 : rfc_; }
          else { v_[i] = vi; g_[i] = gi * es_; }
        } else ref_[i] = r - 1;
        ring_[base + i] = 0;
        const vv = v_[i], gg = g_[i];
        if (ref_[i] === 0 && vv < EPS && vv > -EPS && gg < EPS && gg > -EPS) {
          let pending = false;
          for (let k = 0; k < R_; k++) if (ring_[k * n_ + i] !== 0) { pending = true; break; }
          if (!pending) { v_[i] = 0; g_[i] = 0; awake_[i] = 0; list_[q] = list_[--na]; continue; }   // back to sleep
        }
        q++;
      }
    }
    for (let k = 0; k < nT_; k++) {                              // Poisson input of the video-driven neurons
      const p = prob_[tgroup_[k]];
      if (p > 0 && Math.random() < p) {
        const i = targets_[k];
        if (lastFire_[i] !== step) { fired_[nf++] = i; lastFire_[i] = step; v_[i] = 0; g_[i] = 0; }
      }
    }
    for (let f = 0; f < nf; f++) {
      const i = fired_[f];
      if (counts_[i] < 255) counts_[i]++;
      groupSpikes[group_[i]]++;
      if (isGf_[i]) { gfTimes.push(simT + s * dt / 1000); groupSpikes[6]++; }   // the giant fiber is also a descending neuron
      if (full) {
        for (let j = indptr_[i], e = indptr_[i + 1]; j < e; j++) ring_[wbase + post_[j]] += wf_[j];
      } else {
        for (let j = indptr_[i], e = indptr_[i + 1]; j < e; j++) {
          const t = post_[j];
          ring_[wbase + t] += wf_[j];
          if (!awake_[t]) { awake_[t] = 1; list_[na++] = t; }     // input on the way: wake the target
        }
      }
    }
    if (!full && na > BUSY) full = true;                          // busy: switch to the plain loop
    else if (full && (step & 255) === 0) {                        // every 256 steps: who is still active?
      na = 0;
      for (let i = 0; i < n_; i++) {
        const vv = v_[i], gg = g_[i];
        let on = ref_[i] !== 0 || vv >= EPS || vv <= -EPS || gg >= EPS || gg <= -EPS;
        for (let k = 0; !on && k < R_; k++) on = ring_[k * n_ + i] !== 0;
        awake_[i] = on ? 1 : 0;
        if (on) list_[na++] = i;
      }
      if (na < QUIET) { full = false; for (let i = 0; i < n_; i++) if (!awake_[i]) { v_[i] = 0; g_[i] = 0; } }   // quiet again
    }
  }
  nAwake = na; fullMode = full;
  simT += nSteps * dt / 1000;
}

function tick() {
  if (!running) return;
  const t0 = performance.now();
  const wall = (t0 - wallStart) / 1000 - lost;
  if (wall - simT > 0.3) lost += wall - simT - 0.05;             // too slow for real time: skip ahead, report it
  const stepsPerWindow = Math.round(WINDOW * 1000 / dt);
  while (simT < (performance.now() - wallStart) / 1000 - lost && performance.now() - t0 < 40) {
    const tb = performance.now();
    simulate(stepsPerWindow);
    busyMs = busyMs * 0.95 + (performance.now() - tb); busySim = busySim * 0.95 + WINDOW;   // recent compute cost
    const rates = new Float32Array(9), dur = simT - windowStart;
    for (let k = 0; k < 9; k++) rates[k] = groupSize[k] ? groupSpikes[k] / (groupSize[k] * dur) : 0;
    const out = counts.slice();
    postMessage({ type: 'frame', counts: out, rates, gf: gfTimes, simT, windowS: dur, cost: busyMs / 1000 / busySim, awake: nAwake,
      speed: simT / Math.max(1e-6, (performance.now() - wallStart) / 1000) }, [out.buffer]);
    counts.fill(0); groupSpikes.fill(0); gfTimes = []; windowStart = simT;
  }
  setTimeout(tick, 2);
}

onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') await init(m);
    else if (m.type === 'rates') { hz = m.hz; for (let k = 0; k < hz.length; k++) prob[k] = hz[k] * dt / 1000; }
    else if (m.type === 'start') {
      if (!running) { running = true; wallStart = performance.now() - simT * 1000; lost = 0; setTimeout(tick, 0); }
    } else if (m.type === 'stop') running = false;
  } catch (err) { postMessage({ type: 'error', message: String(err && err.message || err) }); }
};
