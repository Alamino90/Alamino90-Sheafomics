"""Validation of matrix-valued maps (seeded; ~2 minutes). Writes validation/results_matrix_maps.md."""
import time
from pathlib import Path

import numpy as np

from sheafomics import compare_groups, simulate_apoptosis, simulate_rotation_chain

SEEDS, M, PERMS = 30, 100, 100


def frob_p(sheaf, d, seed):
    r = compare_groups(sheaf, d, n_perm=PERMS, seed=seed, relation_tests=False)
    return r.stats.set_index("statistic").loc["Frobenius distance", "p"]


def rotation(flipped):
    out = {k: [] for k in ("scalar (same-layer)", "cca", "regression", "procrustes")}
    for sd in range(SEEDS):
        st = simulate_rotation_chain(m=M, seed=sd, flipped=flipped)
        d, _ = st.data.standardise()
        out["scalar (same-layer)"].append(frob_p(st.scalar_sheaf(), d, sd))
        for meth in ("cca", "regression", "procrustes"):
            out[meth].append(frob_p(st.map_sheaf(meth), d, sd))
    return {k: float(np.mean(np.array(v) < 0.05)) for k, v in out.items()}


t = time.time()
power, null = rotation(True), rotation(False)
c = simulate_apoptosis(m=10).sheaf().cohomology()
lines = ["# Validation: matrix-valued maps and cohomology", "",
         f"Rotation chain (6 genes x 2 layers; direction of 2 of 5 relations flips; {M} samples per group, "
         f"{PERMS} permutations, {SEEDS} seeds). Rejection rate of the Frobenius test at p < 0.05.", "",
         "| sheaf | direction flips (power) | no change (false positives) |", "|---|---|---|"]
lines += [f"| {k} | {power[k]:.2f} | {null[k]:.2f} |" for k in power]
lines += ["", f"Cohomology of the 7-gene apoptosis sheaf: {c['coords']} coordinates, {c['rows']} relations, "
          f"dim H0 = {c['h0']}, dim H1 = {c['h1']} (balanced prior signs; H1 = {c['rows']} - {c['coords']} + 1).", "",
          f"Runtime {time.time() - t:.0f} s."]
Path(__file__).with_name("results_matrix_maps.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
