"""Phase 1 scaling probe (CPU/memory load test, NOT an experiment).

Drives N random neurons in the FlyWire v783 model with ONE PoissonGroup + 1:1 Synapses,
instead of the repo's one-PoissonInput-object-per-neuron approach. Each Poisson spike adds
w_syn * f_poi to the target's membrane potential, i.e. the same input the repo uses.
Purpose: estimate cost when thousands of visual neurons are driven (Phase 3/4).

Usage: python pipeline/phase1_scaling_probe.py N T_MS
"""
import sys, time
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[1] / "brain_model" / "Drosophila_brain_model"
sys.path.insert(0, str(REPO))
from brian2 import PoissonGroup, Synapses, Network, ms, seed  # noqa: E402
from model import create_model, default_params as P  # noqa: E402

n, T = int(sys.argv[1]), float(sys.argv[2])
seed(0)
neu, syn, mon = create_model(REPO / "Completeness_783.csv", REPO / "Connectivity_783.parquet", P)
idx = np.random.default_rng(123).choice(len(neu), n, replace=False)
pg = PoissonGroup(n, rates=P["r_poi"])
inp = Synapses(pg, neu, on_pre="v += w_in", namespace={"w_in": P["w_syn"] * P["f_poi"]})
inp.connect(i=np.arange(n), j=idx)
neu.rfc[idx] = 0 * ms  # as in the repo: no refractory period for Poisson targets
net = Network(neu, syn, mon, pg, inp)
t = time.time(); net.run(T * ms); dt = time.time() - t
print(f"N={n} T={T:.0f}ms wall={dt:.1f}s ({dt / (T / 1000):.1f} s per simulated s) "
      f"spikes={mon.num_spikes} active_neurons={len(np.unique(mon.i[:]))}")
