"""Statistics example (mirrors Tutorial 04): permutation test, multiple testing, bootstrap CI, three groups, density scan.
    python examples/statistical_example.py"""
import warnings
import numpy as np
from sheafomics import (PLANTED, SUBTYPE_TRUTH, compare_groups, compare_multi, compare_scans, simulate_apoptosis,
                      simulate_apoptosis_subtypes, simulate_module_study)

warnings.filterwarnings("ignore")

study = simulate_apoptosis(m=60, seed=7)
data, _ = study.data.standardise()
sheaf = study.sheaf()

# two groups: global test + per-relation tests (BH-adjusted); use >= 1000 permutations for real analyses
res = compare_groups(sheaf, data, reference="Normal", n_perm=1000, seed=0)
print(res.stats.round(4).to_string(index=False))
flagged = list(res.significant(0.05)["label"])
print("\nflagged:", flagged, "\nplanted among them:", sorted(set(flagged) & set(PLANTED)))

# bootstrap 95% interval for the weight change of every relation (resample within group)
M = data.matrix(sheaf.coords)
ref = (data.groups == "Normal").to_numpy()
rng = np.random.default_rng(1)
boot = np.array([sheaf.fit(M[~ref][rng.integers(0, (~ref).sum(), (~ref).sum())]).w
                 - sheaf.fit(M[ref][rng.integers(0, ref.sum(), ref.sum())]).w for _ in range(300)])
lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
for lab, d, a, b in zip(res.relations["label"], res.relations["w_diff"], lo, hi):
    if lab in flagged:
        print(f"  {lab:<18} change {d:+.2f}  95% CI [{a:+.2f}, {b:+.2f}]")

# three groups
sub = simulate_apoptosis_subtypes(m=50, seed=3)
sd, _ = sub.data.standardise()
mres = compare_multi(sub.sheaf(), sd, n_perm=300, seed=0)
print(f"\nomnibus p = {mres.omnibus['p']:.4f}\n", mres.pairs.round(4).to_string(index=False))
print("planted per subtype:", {k: list(v) for k, v in SUBTYPE_TRUTH.items()})

# threshold-free density scan on a single expression layer (no edge table needed)
ms = simulate_module_study(seed=11)
scan = compare_scans(ms.X, ms.groups, densities=(0.05, 0.1, 0.2), metrics=("trace", "gap"), n_perm=200, seed=0,
                     reference="Normal")
print("\n", scan.stats.round(4).to_string(index=False))
