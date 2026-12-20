"""Regenerate the figure gallery of docs/VIZ.md on synthetic data (needs matplotlib).

    python docs/viz/make_gallery.py [output_folder]        # default: docs/viz/gallery
"""
import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

import sheafomics as sn
import sheafomics.viz as viz

matplotlib.use("Agg")
warnings.simplefilter("ignore")
out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "gallery")
out.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(out / f"{name}.png", dpi=75, bbox_inches="tight")
    viz.close_figure(fig)


study = sn.simulate_apoptosis(m=80, seed=1)
data, _ = study.data.standardise()
sheaf = study.sheaf()
res = sn.compare_groups(sheaf, data, reference="Normal", n_perm=200, seed=0, keep_null=True)
save(viz.plot_data_overview(data, sheaf), "overview")
save(viz.plot_sheaf_design(sheaf, backend="matplotlib"), "design")
save(viz.plot_relation_volcano(res, backend="matplotlib"), "relation_volcano")
save(viz.plot_permutation_null(res, top=3), "permutation_null")
save(viz.plot_weight_scatter(res, backend="matplotlib"), "weight_scatter")
save(viz.plot_multilayer_network(sheaf, res, backend="matplotlib", q_max=0.05), "network")
te = viz.compute_energy_tables(sheaf, data, res)
save(viz.plot_gene_layer_energy(te), "energy_gene_layer")
save(viz.plot_gene_ranking(te), "gene_ranking")
ts = viz.compute_spectral_tables(sheaf, data, res)
save(viz.plot_spectra(ts), "spectra")
save(viz.plot_cohomology(ts), "cohomology")

rot = sn.simulate_rotation_chain(m=150, seed=2, flip=(2, 3))
d2, _ = rot.data.standardise()
ms = sn.matrix_maps(rot.stalks, [(u, v) for u, v, _ in rot.edges], method="cca", within=())
save(viz.plot_restriction_maps(d2, sheaf=ms, max_edges=3)[0], "restriction_maps")

rng = np.random.default_rng(3)


def blocks(m, loads):
    z = rng.normal(size=(m, len(loads)))
    X = rng.normal(size=(m, 20 * len(loads)))
    for i, ld in enumerate(loads):
        X[:, 20 * i:20 * (i + 1)] += ld * z[:, [i]]
    return X


X = pd.DataFrame(np.vstack([blocks(80, (1, 1, 1)), blocks(80, (1, 0, 1))]), columns=[f"g{i:02d}" for i in range(60)])
grp = pd.Series(["Normal"] * 80 + ["Disease"] * 80)
boot = viz.bootstrap_scan(X, grp, densities=np.geomspace(0.01, 0.45, 12), method="pearson", n_boot=80)
save(viz.plot_scan_with_ci(boot), "scan_ci")

sub = sn.simulate_apoptosis_subtypes(m=60, seed=1)
d3, _ = sub.data.standardise()
save(viz.plot_multigroup(sn.compare_multi(sub.sheaf(), d3, n_perm=50, seed=0)), "multigroup")

mod = sn.simulate_module_study(m=80, seed=1)
lab = sn.detect_modules(mod.X)
eig = sn.module_eigengenes(mod.X, lab)
save(viz.plot_modules(lab, eig, groups=mod.groups, traits=mod.traits), "modules")
w = sn.compare_wgcna(mod.X, pd.Series(["A"] * 40 + ["B"] * 40, index=mod.X.index), n_perm=50, seed=0)
save(viz.plot_wgcna_comparison(w), "wgcna")

W = np.abs(rng.normal(size=(12, 12)))
W = (W + W.T) / 2
np.fill_diagonal(W, 0)
cx = sn.clique_complex(W, 0.6)
save(viz.plot_hodge(cx, rng.normal(size=cx.n_edges)), "hodge")
print(f"{len(list(out.glob('*.png')))} figures in {out}")
