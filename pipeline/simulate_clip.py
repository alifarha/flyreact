"""Phase 4: run the whole-brain model on a clip, with visual input that follows the video.

Pipeline: features (pipeline/extract_features.py) -> input rate per driven neuron per 100 ms bin
(pipeline/mapping.json: rate = maxHz * x / (x + x50)) -> Shiu et al. model (unchanged), where one
PoissonGroup whose rates come from a Brian2 TimedArray feeds the 15,848 mapped visual neurons
(same input strength per spike as the original code: w_syn * f_poi).

Memory: the run is split into chunks; after each chunk spikes are binned (per neuron, per bin) and the
raw spike list is dropped, so long clips fit in a few GB.

Usage:
  python pipeline/simulate_clip.py results/features/html_invaders.features.json --seeds 0 1 2
  python pipeline/simulate_clip.py clips/mygame.mp4 --seeds 0      # extracts features first if needed
Output (results/sim/<clip>/):
  seed<k>.npz  counts (sparse: bin, neuron, n), gf_spikes, group rates per bin, timing
  rates_in.npz the input rates used (per channel+side, per bin)
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "brain_model" / "Drosophila_brain_model"
sys.path.insert(0, str(REPO))
from brian2 import (Network, PoissonGroup, Synapses, SpikeMonitor, TimedArray,  # noqa: E402
                    Hz, ms, mV, seed as b2seed, defaultclock)
from model import create_model, default_params as P  # noqa: E402


def load_features(arg: Path) -> dict:
    if arg.suffix == ".json":
        return json.loads(arg.read_text())
    feat = ROOT / "results" / "features" / f"{arg.stem}.features.json"
    if not feat.exists():
        subprocess.run([sys.executable, str(ROOT / "pipeline" / "extract_features.py"), str(arg)], check=True)
    return json.loads(feat.read_text())


def input_rates(feats: dict, cfg: dict, inp: pd.DataFrame, targets: np.ndarray):
    """rates[bin, k] in Hz for input neuron targets[k]; also per-channel summary."""
    bins = feats["bins"]
    n = len(bins)
    pos = {m: k for k, m in enumerate(targets)}
    rates = np.zeros((n, len(targets)), np.float32)
    per_channel = {}
    chans = {c["name"]: c for c in cfg["channels"]}
    for (ch, side), d in inp.groupby(["channel", "side"]):
        c = chans[ch]
        key = c["feature"] + side
        x = np.array([b.get(key, 0.0) for b in bins], np.float64)
        r = c["maxHz"] * x / (x + c["x50"])
        per_channel[ch + side] = r.astype(np.float32)
        cols = [pos[m] for m in d.model_index]
        rates[:, cols] = np.maximum(rates[:, cols], r[:, None].astype(np.float32))
    return rates, per_channel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip", type=Path, nargs="?", help="features .json or a video file")
    ap.add_argument("--rates_npz", type=Path, default=None,
                    help="experiments: read per-neuron input rates from a file (clip, binMs, targets, "
                         "rates[bins x targets]) instead of features + mapping.json")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--chunk_s", type=float, default=2.0, help="simulate this many seconds between spike binning")
    ap.add_argument("--max_s", type=float, default=None, help="only simulate the first N seconds")
    ap.add_argument("--silence", nargs="+", default=[], metavar="CHANNEL",
                    help="silence input channels (e.g. LPLC2 LC4): their outgoing synapses are set to zero, the method "
                         "of Shiu et al., and they receive no input. Output goes to <clip>__no-<channels>/")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "sim")
    a = ap.parse_args()

    rd = pd.read_csv(ROOT / "results/mapping/readout_neurons.csv")
    if a.rates_npz:
        z = np.load(a.rates_npz)
        name, bin_ms = str(z["clip"]), float(z["binMs"])
        targets, in_rates, per_channel = z["targets"], z["rates"].astype(np.float32), {}
        if a.max_s:
            in_rates = in_rates[: int(round(a.max_s * 1000 / bin_ms))]
    else:
        feats = load_features(a.clip)
        name = feats["clip"]
        bin_ms = feats["binMs"]
        if a.max_s:
            feats["bins"] = feats["bins"][: int(round(a.max_s * 1000 / bin_ms))]
        cfg = json.loads((ROOT / "pipeline" / "mapping.json").read_text())
        inp = pd.read_csv(ROOT / "results/mapping/input_neurons.csv")
        targets = np.array(sorted(inp.model_index.unique()))
        in_rates, per_channel = input_rates(feats, cfg, inp, targets)
        if a.silence:
            unknown = set(a.silence) - set(inp.channel)
            if unknown:
                raise SystemExit(f"Unknown channel(s) to silence: {sorted(unknown)}. Choose from {sorted(set(inp.channel))}")
            silenced = inp.loc[inp.channel.isin(a.silence), "model_index"].unique()
            in_rates[:, np.isin(targets, silenced)] = 0
            name += "__no-" + "-".join(a.silence)
    n_bins = len(in_rates)
    T = n_bins * bin_ms / 1000
    out = a.out / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "rates_in.npz", binMs=bin_ms, **per_channel)
    print(f"[{name}] {n_bins} bins ({T:.1f} s), {len(targets)} driven neurons, "
          f"mean input {in_rates.mean():.1f} Hz, max {in_rates.max():.1f} Hz", flush=True)

    t0 = time.time()
    neu, syn, _ = create_model(REPO / "Completeness_783.csv", REPO / "Connectivity_783.parquet", P)
    N = len(neu)
    if a.silence and not a.rates_npz:
        syn.w[np.isin(np.asarray(syn.i[:]), silenced)] = 0 * mV
        print(f"[{name}] silenced {len(silenced)} neurons ({', '.join(a.silence)})", flush=True)
    ta = TimedArray(in_rates * Hz, dt=bin_ms * ms)          # ta(t, i): rate of input i during the current bin
    pg = PoissonGroup(len(targets), rates="ta(t, i)", namespace={"ta": ta})
    feed = Synapses(pg, neu, on_pre="v += w_in", namespace={"w_in": P["w_syn"] * P["f_poi"]})
    feed.connect(i=np.arange(len(targets)), j=targets)
    neu.rfc[targets] = 0 * ms                            # as in the repo for Poisson-driven neurons
    net = Network(neu, syn, pg, feed)
    net.store("init")
    t_build = time.time() - t0
    gf = rd.loc[rd.group == "giant", "model_index"].values
    groups = {g: d.model_index.values for g, d in rd.groupby("group")}

    for s in a.seeds:
        net.restore("init")
        b2seed(s)
        np.random.seed(s)
        bins_all, neur_all, cnt_all, gf_sp = [], [], [], []
        t_sim = 0.0
        done = 0.0
        while done < T - 1e-9:
            step = min(a.chunk_s, T - done)
            mon = SpikeMonitor(neu)
            net.add(mon)
            t1 = time.time()
            net.run(step * 1000 * ms)
            t_sim += time.time() - t1
            spk_i = np.asarray(mon.i[:], np.int64)
            spk_t = np.asarray(mon.t[:] / ms, np.float64)
            net.remove(mon)
            del mon
            b = np.minimum((spk_t // bin_ms).astype(np.int64), n_bins - 1)
            key = b * N + spk_i
            u, c = np.unique(key, return_counts=True)
            bins_all.append((u // N).astype(np.int16)); neur_all.append((u % N).astype(np.int32)); cnt_all.append(c.astype(np.int16))
            m = np.isin(spk_i, gf)
            gf_sp += list(zip(spk_i[m].tolist(), (spk_t[m] / 1000).round(4).tolist()))
            done += step
            print(f"  seed {s}: {done:5.1f}/{T:.1f} s simulated, {len(spk_i):,} spikes in chunk, "
                  f"{t_sim / done:.1f} s wall per simulated s", flush=True)
        cb, cn, cc = np.concatenate(bins_all), np.concatenate(neur_all), np.concatenate(cnt_all)
        # group rate per bin = spikes / (neurons * bin length)
        grp = {}
        for g, ids in groups.items():
            mask = np.zeros(N, bool); mask[ids] = True
            sel = mask[cn]
            gr = np.bincount(cb[sel], weights=cc[sel], minlength=n_bins) / (len(ids) * bin_ms / 1000)
            grp[g] = gr.astype(np.float32)
        np.savez_compressed(out / f"seed{s}.npz", bin=cb, neuron=cn, count=cc, n_neurons=N, binMs=bin_ms,
                            gf_spikes=np.array(gf_sp, dtype=np.float64).reshape(-1, 2),
                            group_names=np.array(list(grp)), group_rates=np.stack(list(grp.values())),
                            wall_sim_s=t_sim, sim_s=T, build_s=t_build, seed=s)
        tot = int(cc.sum())
        print(f"[{name}] seed {s}: {tot:,} spikes, {len(np.unique(cn)):,} active neurons, GF spikes {len(gf_sp)}, "
              f"{t_sim:.0f} s wall for {T:.1f} s ({t_sim / T:.1f} s/s) -> {out / f'seed{s}.npz'}", flush=True)


if __name__ == "__main__":
    main()
