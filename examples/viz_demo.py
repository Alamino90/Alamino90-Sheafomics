"""sheafomics.viz tour: tables, single figures and the one-call report (needs `pip install "sheafomics[viz]"` for the figures).

    python examples/viz_demo.py [output_folder]
"""
import sys
import warnings

from sheafomics import compare_groups, simulate_apoptosis
import sheafomics.viz as viz

warnings.simplefilter("ignore")
out = sys.argv[1] if len(sys.argv) > 1 else "viz_demo_out"
print("plotting back-ends installed:", viz.available_backends() or "none (tables still work)")

study = simulate_apoptosis(m=60, seed=1)
data, _ = study.data.standardise()
sheaf = study.sheaf()
res = compare_groups(sheaf, data, reference="Normal", n_perm=100, seed=0)

# 1. numbers first: no plotting library needed
print(viz.rank_relations(res, by="E_diff", top=5)[["label", "w_diff", "E_diff", "q_w"]].round(3).to_string(index=False))
tables = viz.compute_energy_tables(sheaf, data, res)
print("\ngenes with the largest energy change:", list(tables.gene_ranking.index[:3]))

# 2. one figure at a time (Plotly if installed, else Matplotlib)
if viz.available_backends():
    viz.plot_relation_volcano(res, save=f"{out}_volcano." + ("html" if viz.has_plotly() else "png"))

# 3. everything in one call: figures + index.html
rep = viz.write_viz_report(out, res, sheaf, data)
print(f"\n{len(rep.figures)} figures written to {rep.outdir}; not drawn: {rep.skipped or 'nothing'}")
