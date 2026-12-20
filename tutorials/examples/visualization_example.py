"""Visualisation example (mirrors Tutorial 05): volcano, network, network focused on one gene, and the one-call report.
    python examples/visualization_example.py [output_folder]"""
import sys
import warnings
import matplotlib
matplotlib.use("Agg")                      # remove this line (or use another backend) to open the figures in windows
import matplotlib.pyplot as plt
import sheafomics.viz as viz
from sheafomics import compare_groups, simulate_apoptosis

warnings.filterwarnings("ignore")
out = sys.argv[1] if len(sys.argv) > 1 else "outputs/viz_example"
study = simulate_apoptosis(m=60, seed=1)
data, _ = study.data.standardise()
sheaf = study.sheaf()
result = compare_groups(sheaf, data, reference="Normal", n_perm=200, seed=0)

import os
os.makedirs(out, exist_ok=True)
viz.save_figure(viz.plot_relation_volcano(result, backend="matplotlib"), f"{out}/volcano.png", dpi=200)
viz.save_figure(viz.plot_multilayer_network(sheaf, result, backend="matplotlib", q_max=0.05), f"{out}/network.png", dpi=200)

# 3rd figure: the network focused on the gene with the largest energy change (no x/y axes; legend, colour bar and key at the side)
top_gene = viz.compute_energy_tables(sheaf, data, result).gene_ranking.index[0]
fig = viz.plot_multilayer_network(sheaf, result, backend="matplotlib", q_max=0.05, highlight=top_gene,
                                  title=f"Focus on {top_gene}: {result.other} vs {result.reference}")
viz.save_figure(fig, f"{out}/network_focus.png", dpi=200)
if matplotlib.get_backend().lower() != "agg":
    plt.show()
report = viz.write_viz_report(f"{out}/report", result, sheaf, data, interactive=False)
print(f"{len(report.figures)} figures in {report.outdir}; open {report.index}")
