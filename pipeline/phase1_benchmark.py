"""Phase 1 benchmark: build the Shiu et al. whole-brain LIF model unchanged and
time how long one simulated second takes on this machine.

Uses the repo's own create_model() and poi() from brain_model/Drosophila_brain_model/model.py
with the right-hemisphere sugar-neuron stimulus from the repo's example.ipynb.

Usage:
  python pipeline/phase1_benchmark.py --version 630 --t_run_ms 1000 --n_run 1 --out results/phase1
"""
import argparse, json, sys, time, resource, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "brain_model" / "Drosophila_brain_model"
sys.path.insert(0, str(REPO))

from brian2 import Network, ms, Hz, seed as b2seed, prefs  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from model import create_model, poi, default_params, get_spk_trn  # noqa: E402

# Sugar-sensing GRNs, right hemisphere (copied from the repo's example.ipynb, FlyWire v630 IDs)
NEU_SUGAR = [
    720575940624963786, 720575940630233916, 720575940637568838, 720575940638202345,
    720575940617000768, 720575940630797113, 720575940632889389, 720575940621754367,
    720575940621502051, 720575940640649691, 720575940639332736, 720575940616885538,
    720575940639198653, 720575940620900446, 720575940617937543, 720575940632425919,
    720575940633143833, 720575940612670570, 720575940628853239, 720575940629176663,
    720575940611875570,
]
FILES = {
    "630": ("2023_03_23_completeness_630_final.csv", "2023_03_23_connectivity_630_final.parquet"),
    "783": ("Completeness_783.csv", "Connectivity_783.parquet"),
}

def rss_gb():
    # ru_maxrss is KB on Linux, bytes on macOS
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024**3 if sys.platform == "darwin" else 1024**2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="630", choices=FILES)
    ap.add_argument("--t_run_ms", type=float, default=1000)
    ap.add_argument("--n_run", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rate_hz", type=float, default=None, help="override r_poi (repo default 150 Hz)")
    ap.add_argument("--load_test", type=int, default=0,
                    help="stimulate N random neurons instead of sugar GRNs (CPU load test only, not an experiment)")
    ap.add_argument("--out", default=str(ROOT / "results" / "phase1"))
    a = ap.parse_args()

    comp, con = (REPO / f for f in FILES[a.version])
    params = dict(default_params)
    params["t_run"] = a.t_run_ms * ms
    if a.rate_hz is not None:
        params["r_poi"] = a.rate_hz * Hz

    df_comp = pd.read_csv(comp, index_col=0)
    flyid2i = {j: i for i, j in enumerate(df_comp.index)}
    i2flyid = {i: j for j, i in flyid2i.items()}
    exc = [flyid2i[n] for n in NEU_SUGAR if n in flyid2i]
    if a.load_test:
        exc = list(np.random.default_rng(123).choice(len(df_comp), a.load_test, replace=False))
        print(f"[info] LOAD TEST: stimulating {a.load_test} random neurons", flush=True)
    print(f"[info] FlyWire v{a.version}: {len(df_comp)} neurons; stimulating {len(exc)}/{len(NEU_SUGAR)} sugar GRNs at {params['r_poi']}", flush=True)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    timings = []
    for trial in range(a.n_run):
        b2seed(a.seed + trial); np.random.seed(a.seed + trial)
        t0 = time.time()
        neu, syn, spk_mon = create_model(comp, con, params)
        poi_inp, neu = poi(neu, exc, [], params)
        net = Network(neu, syn, spk_mon, *poi_inp)
        t_build = time.time() - t0
        print(f"[trial {trial}] build {t_build:.1f}s  rss {rss_gb():.2f} GB", flush=True)
        t1 = time.time()
        net.run(params["t_run"])
        t_sim = time.time() - t1
        spk = get_spk_trn(spk_mon)
        n_spk = sum(len(v) for v in spk.values())
        print(f"[trial {trial}] simulated {a.t_run_ms:.0f} ms in {t_sim:.1f}s wall  "
              f"({t_sim / (a.t_run_ms/1000):.1f} s per simulated s)  spikes {n_spk}  active neurons {len(spk)}  rss {rss_gb():.2f} GB", flush=True)
        timings.append({"trial": trial, "build_s": t_build, "sim_s": t_sim, "spikes": n_spk, "active": len(spk)})
        rows = [(i2flyid[i], trial, float(t)) for i, ts in spk.items() for t in ts]
        pd.DataFrame(rows, columns=["flywire_id", "trial", "t"]).to_parquet(out / f"{'load' + str(a.load_test) if a.load_test else 'sugarR'}_v{a.version}_seed{a.seed + trial}.parquet")
        del net, neu, syn, spk_mon, poi_inp

    rep = {"version": a.version, "t_run_ms": a.t_run_ms, "trials": timings,
           "peak_rss_gb": rss_gb(), "platform": sys.platform, "cpus": os.cpu_count()}
    (out / f"timing_v{a.version}.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))

if __name__ == "__main__":
    main()
