"""Validation of variance changes, three groups and modules (seeded; ~3 minutes). Writes validation/results_groups_modules.md."""
import time
from pathlib import Path

import numpy as np

from sheafomics import (Dataset, adjusted_rand_index, compare_groups, compare_multi, detect_modules, module_eigengenes,
                      module_trait, simulate_apoptosis, simulate_apoptosis_subtypes, simulate_module_study)

t0 = time.time()
out = ["# Validation: variance change, three groups, modules and traits", ""]

# 1. calibration of the three global statistics when group 2's coordinates are rescaled by exp(s z), z ~ N(0,1)
out += ["## 1. Variance change (null study, 100 seeds, 60 samples per group, 100 permutations): rejection rate at p < 0.05", "",
        "| centering | trace | gap | Frobenius |", "|---|---|---|---|"]
for center in (True, "standardise"):
    rej = np.zeros(3)
    for k in range(100):
        st = simulate_apoptosis(m=60, seed=k, effect=0.0)
        X = st.data.X.copy()
        dis = (st.data.groups == "Disease").to_numpy()
        z = np.random.default_rng(10_000 + k).normal(size=X.shape[1])
        X.loc[dis, :] = X.loc[dis, :].to_numpy() * np.exp(1.0 * z)
        d, _ = Dataset(X, st.data.groups).standardise()
        r = compare_groups(st.sheaf(), d, n_perm=100, seed=k, center=center, relation_tests=False)
        rej += r.stats["p"].to_numpy() < 0.05
    out.append(f"| {center} | " + " | ".join(f"{x / 100:.2f}" for x in rej) + " |")

# 2. three groups
out += ["", "## 2. Three groups (omnibus test, 30 seeds, 60 samples per group, 100 permutations)", "",
        "| design | omnibus rejection at p < 0.05 |", "|---|---|"]
for name, eff in (("two subtypes with planted lesions", 1.0), ("no difference (null)", 0.0)):
    rej = 0
    for k in range(30):
        st = simulate_apoptosis_subtypes(m=60, seed=500 + k, effect=eff)
        d, _ = st.data.standardise()
        rej += compare_multi(st.sheaf(), d, n_perm=100, seed=k, pairwise=False).omnibus["p"] < 0.05
    out.append(f"| {name} | {rej / 30:.2f} |")

# 3. modules
out += ["", "## 3. Module detection and trait association (30 synthetic studies: 3 modules x 20 genes + 15 background, 120 samples)", "",
        "| method | median adjusted Rand index | trait1 linked to module 2 (q < 0.05) | trait2 (noise) linked to any module (q < 0.05) |",
        "|---|---|---|---|"]
for method in ("tom", "spectral"):
    ari, hit, fp = [], 0, 0
    for k in range(30):
        ms = simulate_module_study(seed=700 + k)
        lab = detect_modules(ms.X, method)
        ari.append(adjusted_rand_index(ms.modules, lab))
        mt = module_trait(module_eigengenes(ms.X, lab), ms.traits)
        # the module that holds most of true module 2
        main = lab[ms.modules[ms.modules == 2].index].mode().iloc[0]
        row = mt[(mt["module"] == f"ME{main}") & (mt["trait"] == "trait1")]
        hit += bool(len(row) and row["q"].iloc[0] < 0.05)
        fp += bool((mt.loc[mt["trait"] == "trait2", "q"] < 0.05).any())
    out.append(f"| {method} | {np.median(ari):.2f} | {hit / 30:.2f} | {fp / 30:.2f} |")
out += ["", f"Runtime {time.time() - t0:.0f} s."]
Path(__file__).with_name("results_groups_modules.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
