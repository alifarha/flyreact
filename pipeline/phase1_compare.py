"""Compare our reproduced sugar-GRN run with the repo's shipped results/example/sugarR.parquet."""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "brain_model" / "Drosophila_brain_model"
MN9 = 720575940660219265  # proboscis motor neuron MN9 (from the repo's example.ipynb)

ref = pd.read_parquet(REPO / "results/example/sugarR.parquet")
n_ref = ref["trial"].nunique()
r_ref = ref.groupby("flywire_id").size() / n_ref           # Hz (1 s trials)

sub = sys.argv[1] if len(sys.argv) > 1 else "v630_repro"
files = sorted(glob.glob(str(ROOT / "results/phase1" / sub / "sugarR_v630_seed*.parquet")))
ours = pd.concat([pd.read_parquet(f).assign(trial=i) for i, f in enumerate(files)])
n_ours = len(files)
r_ours = ours.groupby("flywire_id").size() / n_ours

df = pd.concat({"ref": r_ref, "ours": r_ours}, axis=1).fillna(0)
act = df[(df.ref > 1) | (df.ours > 1)]
print(f"reference: {n_ref} trials, {len(r_ref)} active neurons | ours: {n_ours} trials, {len(r_ours)} active neurons")
print(f"neurons >1 Hz in either: {len(act)}; Pearson r = {np.corrcoef(act.ref, act.ours)[0,1]:.3f}; "
      f"Spearman = {act.ref.rank().corr(act.ours.rank()):.3f}")
top_ref = set(r_ref.sort_values(ascending=False).index[:50]); top_ours = set(r_ours.sort_values(ascending=False).index[:50])
print(f"top-50 overlap: {len(top_ref & top_ours)}/50")
print(f"MN9 rate: ref {df.loc[MN9,'ref']:.1f} Hz, ours {df.loc[MN9,'ours']:.1f} Hz")
per_trial = ours[ours.flywire_id == MN9].groupby("trial").size().reindex(range(n_ours), fill_value=0)
print(f"MN9 per-seed rates (ours): {per_trial.tolist()}  mean±sd {per_trial.mean():.1f}±{per_trial.std():.1f}")
print(f"total spikes/trial: ref {len(ref)/n_ref:.0f}, ours {len(ours)/n_ours:.0f}")
