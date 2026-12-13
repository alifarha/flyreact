"""Experiment: can the whole-brain model run without Brian2, fast enough for a live (in-browser) mode?

Re-implements the Shiu et al. model in plain NumPy with an adjustable time step and compares it with the Brian2
results already in results/sim/. Same equations and parameters as brain_model/.../model.py:
  dv/dt = (v0 - v + g) / t_mbr,  dg/dt = -g / tau  (both frozen while refractory), spike if v > v_th,
  reset v = v_rst, g = 0; a presynaptic spike adds w to g of the target after t_dly.
Differences by design: the linear equations are advanced with their exact solution over one step (Brian2 does the
same), spikes are propagated event by event, and a driven neuron simply spikes whenever its Poisson input fires
(in the original each input spike adds 68.75 mV, far above the 7 mV threshold, so the result is the same).

Usage: python pipeline/experiments/live_feasibility.py test_loom_dark --dt 0.1 0.3 0.6
       python pipeline/experiments/live_feasibility.py --export-csr     (binary connectivity for the JS benchmark)
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "brain_model" / "Drosophila_brain_model"
V_TH, T_MBR, TAU, T_RFC, T_DLY, W_SYN = 7.0, 20.0, 5.0, 2.2, 1.8, 0.275     # mV above rest, ms


def load_csr():
    df = pd.read_parquet(REPO / "Connectivity_783.parquet",
                         columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
    n = len(pd.read_csv(REPO / "Completeness_783.csv", usecols=[0]))
    df = df.sort_values("Presynaptic_Index", kind="stable")
    indptr = np.zeros(n + 1, np.int64)
    np.cumsum(np.bincount(df.Presynaptic_Index, minlength=n), out=indptr[1:])
    return n, indptr, df.Postsynaptic_Index.to_numpy(np.int32), df["Excitatory x Connectivity"].to_numpy(np.int16)


def clip_rates(clip):
    """Per-neuron input rate per 100 ms bin, as simulate_clip.py builds it (max over channels)."""
    inp = pd.read_csv(ROOT / "results/mapping/input_neurons.csv")
    z = np.load(ROOT / "results/sim" / clip / "rates_in.npz")
    targets = np.array(sorted(inp.model_index.unique()))
    pos = {m: k for k, m in enumerate(targets)}
    rates = np.zeros((len(z["T4aL"]), len(targets)), np.float32)
    for (ch, side), d in inp.groupby(["channel", "side"]):
        cols = [pos[m] for m in d.model_index]
        rates[:, cols] = np.maximum(rates[:, cols], z[ch + side][:, None])
    return targets, rates


def simulate(n, indptr, post, w, targets, rates, dt, seed=0, bin_ms=100.0):
    rng = np.random.default_rng(seed)
    steps_per_bin = int(round(bin_ms / dt))
    delay = max(1, int(round(T_DLY / dt)))
    rfc_steps = int(np.ceil(T_RFC / dt - 1e-9))
    e_m, e_s = np.exp(-dt / T_MBR), np.exp(-dt / TAU)
    a = TAU / (TAU - T_MBR)                       # v(dt) = (v - a g) e_m + a g e_s
    v = np.zeros(n, np.float32)
    g = np.zeros(n, np.float32)
    ref = np.zeros(n, np.int32)
    driven = np.zeros(n, bool); driven[targets] = True
    ring = np.zeros((delay + 1, n), np.float32)
    wf = w.astype(np.float32) * W_SYN
    counts = np.zeros((len(rates), n), np.uint16)
    t0 = time.time()
    step = 0
    for b in range(len(rates)):
        p = rates[b] * (dt / 1000.0)
        for _ in range(steps_per_bin):
            slot = step % (delay + 1)
            free = ref == 0
            g += ring[slot] * free; ring[slot] = 0               # synaptic input arriving now; lost while refractory
            ag = a * g
            v = np.where(free, (v - ag) * e_m + ag * e_s, v)
            g = np.where(free, g * e_s, g)
            ref[~free] -= 1
            fired = v > V_TH
            fired[targets[rng.random(len(targets)) < p]] = True  # Poisson-driven neurons
            idx = np.nonzero(fired)[0]
            if len(idx):
                v[idx] = 0; g[idx] = 0
                ref[idx] = np.where(driven[idx], 0, rfc_steps)   # no refractory period for driven neurons
                counts[b, idx] += 1
                starts, ends = indptr[idx], indptr[idx + 1]
                lens = ends - starts
                if lens.sum():
                    sel = np.repeat(starts - (np.cumsum(lens) - lens), lens) + np.arange(lens.sum())   # all outgoing rows
                    np.add.at(ring[(step + delay) % (delay + 1)], post[sel], wf[sel])
            step += 1
    return counts, time.time() - t0


def summary(counts, rd, bin_ms=100.0):
    dur = counts.shape[0] * bin_ms / 1000
    out = {"spikes": int(counts.sum()), "active": int((counts.sum(0) > 0).sum())}
    for gname, d in rd.groupby("group"):
        out[gname] = counts[:, d.model_index.values].sum() / (len(d) * dur)
    gf = counts[:, rd[rd.group == "giant"].model_index.values].sum(1)
    out["gf_spikes"] = int(gf.sum())
    out["gf_per_s"] = gf[: len(gf) // 10 * 10].reshape(-1, 10).sum(1).tolist()
    return out


def brian_summary(clip, seed, rd, n):
    z = np.load(ROOT / "results/sim" / clip / f"seed{seed}.npz")
    counts = np.zeros((int(z["bin"].max()) + 1, n), np.uint16)
    counts[z["bin"], z["neuron"]] = z["count"]
    return summary(counts, rd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip", nargs="?")
    ap.add_argument("--dt", type=float, nargs="+", default=[0.1])
    ap.add_argument("--max_s", type=float, default=None)
    ap.add_argument("--export-csr", action="store_true")
    a = ap.parse_args()
    n, indptr, post, w = load_csr()
    if a.export_csr:
        out = ROOT / "results" / "live"
        out.mkdir(parents=True, exist_ok=True)
        indptr.astype("<u4").tofile(out / "indptr.u32"); post.astype("<u4").tofile(out / "post.u32"); w.astype("<i2").tofile(out / "w.i16")
        print(f"wrote CSR for {n} neurons, {len(post):,} connections to {out}")
        if not a.clip:
            return
    rd = pd.read_csv(ROOT / "results/mapping/readout_neurons.csv")
    targets, rates = clip_rates(a.clip)
    if a.max_s:
        rates = rates[: int(a.max_s * 10)]
    if a.export_csr:
        out = ROOT / "results" / "live"
        targets.astype("<u4").tofile(out / "targets.u32"); rates.astype("<f4").tofile(out / "rates.f32")
    fmt = lambda s: (f"spikes {s['spikes']:>9,}  active {s['active']:>6,}  optic {s['opticL']:.2f}/{s['opticR']:.2f} Hz  "
                     f"desc {s['descending']:.2f} Hz  GF {s['gf_spikes']:>4}  per s {s['gf_per_s']}")
    if not a.max_s:
        for seed in (0, 1, 2):
            print(f"Brian2 dt 0.1 seed {seed}:      {fmt(brian_summary(a.clip, seed, rd, n))}", flush=True)
    for dt in a.dt:
        counts, wall = simulate(n, indptr, post, w, targets, rates, dt)
        print(f"NumPy  dt {dt:<4} ({wall / (len(rates) / 10):4.1f} s/s): {fmt(summary(counts, rd))}", flush=True)


if __name__ == "__main__":
    main()
