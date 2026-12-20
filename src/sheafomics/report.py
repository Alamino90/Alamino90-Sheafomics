"""Figure and file report for a comparison."""
from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd


def _md_table(df: pd.DataFrame, digits: int = 3) -> str:
    if df.empty:
        return "_(none)_"
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            cells.append(f"{v:.{digits}g}" if isinstance(v, (float, np.floating)) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def _layout(nodes):
    try:
        import networkx as nx
        G = nx.Graph(); G.add_nodes_from(nodes)
        return G, None
    except ImportError:
        return None, None


def _have_matplotlib() -> bool:
    """``True`` when matplotlib can be imported; the report writers skip their figures (not their tables) otherwise."""
    import importlib.util
    return importlib.util.find_spec("matplotlib") is not None


_NO_FIGURE = '_Figure not drawn: matplotlib is not installed (`pip install "sheafomics[plot]"`)._'


def plot_comparison(result, sheaf):
    """Four-panel summary figure (returns a matplotlib Figure; nothing is shown or saved)."""
    from matplotlib import cm
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure

    fig = Figure(figsize=(14, 10), constrained_layout=True)
    axA, axB, axC, axD = fig.subplots(2, 2).ravel()
    rel = result.relations
    ref, oth = result.reference, result.other

    # A: gene graph, colour = weight change, width = mean weight
    nodes = list(sheaf.stalks)
    pairs = [pr for pr in sheaf.row_pairs() if pr is not None]
    agg: dict = {}
    for pr, w1, w2 in zip(pairs, rel.loc[rel["kind"] != "within", "w_ref"], rel.loc[rel["kind"] != "within", "w_other"]):
        agg.setdefault(pr, []).append((w1, w2))
    if agg:
        edge_names = list(agg)
        edges = pd.DataFrame({"w": [np.mean([a for a, _ in agg[k]]) for k in edge_names],
                              "w2": [np.mean([b for _, b in agg[k]]) for k in edge_names]})
        edges["d"] = edges["w2"] - edges["w"]
        edges["m"] = (edges["w"] + edges["w2"]) / 2
        try:
            import networkx as nx
            G = nx.Graph(); G.add_nodes_from(nodes); G.add_edges_from(edge_names)
            pos = nx.spring_layout(G, seed=0)
        except ImportError:
            ang = np.linspace(0, 2 * np.pi, len(nodes), endpoint=False)
            pos = {n: (np.cos(a), np.sin(a)) for n, a in zip(nodes, ang)}
        lim = max(0.1, float(edges["d"].abs().max()))
        import matplotlib
        norm, cmap = Normalize(-lim, lim), matplotlib.colormaps["RdBu_r"]
        for (u, v), (_, row) in zip(edge_names, edges.iterrows()):
            axA.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=cmap(norm(row["d"])),
                     lw=0.8 + 5 * row["m"], alpha=0.85, zorder=1)
        for n in nodes:
            axA.scatter(*pos[n], s=900, color="white", edgecolor="k", zorder=2)
            axA.text(*pos[n], f"{n}\n" + "·".join(sheaf.stalks[n]), ha="center", va="center", fontsize=6, zorder=3)
        fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=axA, shrink=0.6,
                     label=f"mean weight change ({oth} − {ref})")
    axA.margins(0.18)
    axA.set_title("A  Gene graph (edge colour = weight change)", loc="left"); axA.axis("off")

    # B: spectra
    for g, lam in result.spectra.items():
        axB.plot(lam, "o-", ms=3, label=g)
    axB.set(title="B  Sheaf Laplacian spectra", xlabel="index k", ylabel=r"$\lambda_k$"); axB.legend(); axB.grid(alpha=.3)

    # C: relations with the largest weight change
    top = rel.reindex(rel["w_diff"].abs().sort_values(ascending=False).index).head(15)[::-1]
    y = np.arange(len(top))
    axC.hlines(y, top["w_ref"], top["w_other"], color="0.6", lw=2)
    axC.scatter(top["w_ref"], y, label=ref, zorder=3); axC.scatter(top["w_other"], y, label=oth, zorder=3)
    labels = [(l + " *") if ("q_w" in top and q < 0.05) else l
              for l, q in zip(top["label"], top["q_w"] if "q_w" in top else [1.0] * len(top))]
    axC.set_yticks(y); axC.set_yticklabels(labels, fontsize=7)
    axC.set(title="C  Largest weight changes (* = BH q < 0.05)", xlabel="relation weight |r|"); axC.legend(); axC.grid(alpha=.3)

    # D: patient energies
    pe = result.patient_energy
    groups = [ref, oth]
    box = [pe.loc[pe["group"] == g, "energy"] for g in groups]
    try:
        axD.boxplot(box, tick_labels=groups, showfliers=False)
    except TypeError:                       # matplotlib < 3.9
        axD.boxplot(box, labels=groups, showfliers=False)
    axD.set(title="D  Patient energy (pooled sheaf)", ylabel=r"$x^\top L x$"); axD.grid(alpha=.3)
    return fig


def write_report(result, sheaf, outdir, config: dict | None = None, notes=None, inputs=None) -> Path:
    """Write ``summary.md``, ``stats.csv``, ``relations.csv``, ``patient_energy.csv``, ``figure.png``
    and ``run.json`` (parameters and versions) into ``outdir``. Without matplotlib everything but ``figure.png`` is written."""
    import numpy
    import pandas
    import scipy
    from . import __version__
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    result.stats.to_csv(out / "stats.csv", index=False)
    result.relations.to_csv(out / "relations.csv", index=False)
    result.patient_energy.to_csv(out / "patient_energy.csv", index=False)
    drawn = _have_matplotlib()
    if drawn:
        plot_comparison(result, sheaf).savefig(out / "figure.png", dpi=150)

    rel = result.relations
    sig = rel[rel["q_w"] < 0.05].sort_values("q_w") if "q_w" in rel else rel.iloc[0:0]
    bad = rel[~(rel["sign_ok_ref"] & rel["sign_ok_other"])]
    cols = ["label", "w_ref", "w_other", "w_diff"] + (["p_w", "q_w"] if "q_w" in rel else [])
    md = ["# sheafomics report", "",
          f"Reference group: **{result.reference}**; other group: **{result.other}**  ",
          f"Samples: {result.params['n_ref']} vs {result.params['n_other']}; "
          f"{result.params['n_coordinates']} coordinates, {result.params['n_relations']} relations; "
          f"weight rule `{result.params['rule']}`, {result.params['corr']} correlation; "
          f"{result.params['n_perm']} permutations (seed {result.params['seed']}).", "",
          "## Global statistics", "", _md_table(result.stats), "",
          "Primary outputs are the **Frobenius distance** and the relation-level results below. The trace and "
          "gap differences were weak detectors in the synthetic validation (see README) and should be read "
          "together with the relation weights.", "",
          "## Relations with a significant weight change (BH q < 0.05)", "", _md_table(sig[cols]), "",
          "## Largest energy increases", "",
          _md_table(rel.sort_values("E_diff", ascending=False).head(10)[["label", "E_ref", "E_other", "E_diff"]]), "",
          "## Data checks", "", ("\n".join("- " + n for n in notes) if notes else "No concerns found."), "",
          "## Sign agreement with the prior", "",
          f"{len(bad)} of {len(rel)} relations have a data correlation whose sign disagrees with the prior sign "
          "in at least one group." + ("" if bad.empty else " They are listed in `relations.csv`."), "",
          (f"Cohomology of the pooled sheaf: dim H0 = {result.cohomology['h0']} (global sections), "
           f"dim H1 = {result.cohomology['h1']}.\n\n" if result.cohomology else ""),
          f"Patient energy: {result.reference} {result.patient['mean_ref']:.2f}, {result.other} "
          f"{result.patient['mean_other']:.2f}, AUC({result.other} > {result.reference}) = {result.patient['auc']:.3f}.", "",
          "![summary](figure.png)" if drawn else _NO_FIGURE, "",
          "_Correlation is not causation: prior signs are assumptions, and differences are descriptive "
          "until confirmed on independent data._"]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    meta = {"sheafomics": __version__, "python": platform.python_version(), "numpy": numpy.__version__,
            "pandas": pandas.__version__, "scipy": scipy.__version__, "params": result.params,
            "config": config, "inputs_sha256": inputs, "data_checks": notes}
    (out / "run.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return out


def plot_scan(result):
    """Curves of each scanned statistic against density, one line per group."""
    from matplotlib.figure import Figure
    cur = result.curves
    metrics = [m for m in result.stats["metric"] if m in cur]
    k = len(metrics)
    cols = 2 if k > 1 else 1
    fig = Figure(figsize=(6.5 * cols, 4.2 * ((k + 1) // 2)), constrained_layout=True)
    axes = np.atleast_1d(fig.subplots((k + 1) // 2, cols)).ravel()
    pmap = dict(zip(result.stats["metric"], result.stats["p"]))
    for ax, m in zip(axes, metrics):
        for g, sub in cur.groupby("group"):
            ax.plot(sub["density"], sub[m], "o-", ms=4, label=g)
        p = pmap.get(m)
        ax.set(xlabel="edge density", ylabel=m, title=m + ("" if p is None or np.isnan(p) else f"   (area p = {p:.3f})"))
        ax.legend(); ax.grid(alpha=.3)
    for ax in axes[len(metrics):]:
        ax.axis("off")
    return fig


def write_scan_report(result, outdir, layer: str = "") -> Path:
    from . import __version__
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    result.curves.to_csv(out / "scan_curves.csv", index=False)
    result.stats.to_csv(out / "scan_stats.csv", index=False)
    drawn = _have_matplotlib()
    if drawn:
        plot_scan(result).savefig(out / "scan.png", dpi=150)
    p = result.params
    md = ["# sheafomics scan report", "",
          f"Reference **{result.reference}**, other **{result.other}**; layer `{layer}`; {p['method']} correlation, "
          f"weight rule `{p['rule']}`; densities {p['densities']}; {p['n_perm']} permutations (seed {p['seed']}).", "",
          "## Area between the group curves", "", _md_table(result.stats), "",
          "The statistic is the mean absolute difference between the two groups' curves over the grid; "
          "p-values come from permuting group labels. Both groups have the same number of edges at every density.", "",
          "![scan](scan.png)" if drawn else _NO_FIGURE, "",
          f"_sheafomics {__version__}. Descriptive until confirmed on independent data._"]
    (out / "scan_summary.md").write_text("\n".join(md), encoding="utf-8")
    return out


def _plot_module_trait(mt):
    from matplotlib.figure import Figure
    piv = mt.pivot(index="module", columns="trait", values="r")
    fig = Figure(figsize=(1.6 + 1.1 * piv.shape[1], 1.5 + 0.6 * piv.shape[0]), constrained_layout=True)
    ax = fig.subplots()
    im = ax.imshow(piv.to_numpy(float), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns, rotation=45, ha="right")
    ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index)
    q = mt.pivot(index="module", columns="trait", values="q")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            r, qq = piv.iloc[i, j], q.iloc[i, j]
            if r == r:
                ax.text(j, i, f"{r:.2f}" + ("*" if qq < 0.05 else ""), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="correlation (* = BH q < 0.05)")
    ax.set_title("Module eigengene - trait correlations")
    return fig


def write_module_report(labels, eig, kme, mt, outdir, layer: str = "") -> Path:
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    labels.rename_axis("gene").reset_index().to_csv(out / "modules.csv", index=False)
    eig.to_csv(out / "eigengenes.csv")
    kme.to_csv(out / "kME.csv", index=False)
    mt.to_csv(out / "module_trait.csv", index=False)
    drawn = _have_matplotlib()
    if drawn:
        _plot_module_trait(mt).savefig(out / "module_trait.png", dpi=150)
    sizes = labels.value_counts().sort_index()
    md = ["# sheafomics modules report", "", f"Layer `{layer}`; {int((labels > 0).sum())} of {len(labels)} genes assigned to "
          f"{int((sizes.index > 0).sum())} modules (module 0 = unassigned).", "", "## Module sizes", "", _md_table(sizes.rename("genes").rename_axis("module").reset_index()),
          "", "## Significant module-trait correlations (q < 0.05)", "", _md_table(mt[mt["q"] < 0.05]), "",
          "![module-trait](module_trait.png)" if drawn else _NO_FIGURE, "", "_Compact numpy implementation of the standard recipe (TOM clustering, eigengenes, "
          "kME), not the WGCNA R package. Associations are descriptive._"]
    (out / "modules_summary.md").write_text("\n".join(md), encoding="utf-8")
    return out
