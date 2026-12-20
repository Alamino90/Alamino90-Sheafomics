"""Batch figure report (``sheafomics.viz.report``): every applicable figure of one comparison in one folder.

``write_viz_report(outdir, result, sheaf, data)`` draws the data overview, the relation plots, the multi-layer network, the energy
and spectral figures (and the restriction-map figure for a ``MapSheaf``), saves them and writes ``index.html``. A figure family
that cannot be drawn (library not installed, sheaf too large for a dense eigendecomposition, ...) is listed under ``skipped`` with
the reason; the others are still written.
"""
from __future__ import annotations

import html
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from ._adapters import is_map_sheaf
from ._backends import MissingDependencyError, has_plotly
from ._common import close_figure, save_figure

__all__ = ["VizReport", "write_viz_report", "SECTIONS"]
SECTIONS = ("overview", "design", "relations", "null", "network", "energy", "spectral", "restriction")


@dataclass
class VizReport:
    outdir: Path
    figures: dict = field(default_factory=dict)       # name -> file name inside outdir
    skipped: dict = field(default_factory=dict)       # name or section -> reason
    index: Path | None = None


def write_viz_report(outdir, result, sheaf, data, *, sections=SECTIONS, interactive: bool = True, q_max: float = 0.05,
                     dpi: int = 150, max_coords: int = 3000, title: str = "sheafomics visualisation report") -> VizReport:
    """Write the figures of a ``compare_groups`` ``result`` (made with ``sheaf`` on ``data``) into ``outdir``.

    ``interactive``: use Plotly HTML for the network and the relation plots when Plotly is installed (Matplotlib PNG otherwise).
    ``sections``: any of :data:`SECTIONS`. Returns a :class:`VizReport`.
    """
    from . import design, energy, network, null, overview, relations, restriction, spectral
    unknown = [s for s in sections if s not in SECTIONS]
    if unknown:
        raise ValueError(f"unknown sections {unknown}; choose from {SECTIONS}")
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    rep = VizReport(out)
    html_ok = interactive and has_plotly()

    def fail(name, exc):                                          # one failing family must not stop the others
        rep.skipped[name] = str(exc) if isinstance(exc, MissingDependencyError) else f"{type(exc).__name__}: {exc}"
        if not isinstance(exc, MissingDependencyError):
            warnings.warn(f"viz report: {name} skipped ({type(exc).__name__}: {exc})", UserWarning, stacklevel=3)

    def add(name, make, filename):
        try:
            fig = make()
            save_figure(fig, out / filename, dpi=dpi)
            close_figure(fig)
            rep.figures[name] = filename
        except Exception as exc:
            fail(name, exc)

    if "overview" in sections:
        add("data overview", lambda: overview.plot_data_overview(data, sheaf), "overview.png")
    if "design" in sections:
        add("sheaf design", lambda: design.plot_sheaf_design(sheaf, backend="plotly" if html_ok else "matplotlib"),
            "design." + ("html" if html_ok else "png"))
    if "relations" in sections:
        be, ext = ("plotly", "html") if html_ok else ("matplotlib", "png")
        if "q_w" in result.relations:
            add("relation volcano", lambda: relations.plot_relation_volcano(result, backend=be), f"volcano.{ext}")
        add("weight scatter", lambda: relations.plot_weight_scatter(result, backend=be), f"weight_scatter.{ext}")
        add("relation ranking", lambda: relations.plot_relation_ranking(result), "relation_ranking.png")
    if "null" in sections and getattr(result, "null", None):          # only when compare_groups(..., keep_null=True)
        top = 3 if "relations" in result.null else 0
        add("permutation null", lambda: null.plot_permutation_null(result, top=top if "p_w" in result.relations else 0),
            "permutation_null.png")
    if "network" in sections:
        q = q_max if "q_w" in result.relations else None
        add("multi-layer network", lambda: network.plot_multilayer_network(
            sheaf, result, backend="plotly" if html_ok else "matplotlib", q_max=q), "network." + ("html" if html_ok else "png"))
    if "energy" in sections:
        try:
            t = energy.compute_energy_tables(sheaf, data, result)
            for name, fn, fname in (("gene x layer energy", energy.plot_gene_layer_energy, "energy_gene_layer.png"),
                                    ("sample x gene energy", energy.plot_sample_gene_energy, "energy_sample_gene.png"),
                                    ("group energy", energy.plot_group_energy, "energy_group.png"),
                                    ("gene ranking", energy.plot_gene_ranking, "energy_ranking.png")):
                add(name, lambda fn=fn: fn(t), fname)
            if html_ok:
                add("gene x layer energy (interactive)", lambda: energy.plot_gene_layer_energy(t, backend="plotly"),
                    "energy_gene_layer.html")
                add("gene ranking (interactive)", lambda: energy.plot_gene_ranking(t, backend="plotly"), "energy_ranking.html")
        except Exception as exc:
            fail("energy", exc)
    if "spectral" in sections:
        try:
            t = spectral.compute_spectral_tables(sheaf, data, result, max_coords=max_coords)
            for name, fn, fname in (("spectra", spectral.plot_spectra, "spectra.png"),
                                    ("eigenvectors", spectral.plot_eigenvectors, "eigenvectors.png"),
                                    ("global sections", spectral.plot_global_sections, "sections.png"),
                                    ("cohomology", spectral.plot_cohomology, "cohomology.png")):
                add(name, lambda fn=fn: fn(t), fname)
            if html_ok:
                add("spectra (interactive)", lambda: spectral.plot_spectra(t, backend="plotly"), "spectra.html")
        except Exception as exc:
            fail("spectral", exc)
    if "restriction" in sections and is_map_sheaf(sheaf):
        add("restriction maps", lambda: restriction.plot_restriction_maps(data, sheaf=sheaf)[0], "restriction_maps.png")
    rep.index = _write_index(out, rep, result, title)
    return rep


def _write_index(out: Path, rep: VizReport, result, title: str) -> Path:
    from .. import __version__
    rows = [f"<h1>{html.escape(title)}</h1>",
            f"<p>{html.escape(str(result.other))} vs {html.escape(str(result.reference))}; sheafomics {__version__}. "
            "Descriptive until confirmed on independent data.</p>"]
    for name, fname in rep.figures.items():
        rows.append(f"<h2>{html.escape(name)}</h2>")
        rows.append(f'<p><a href="{fname}">{fname}</a></p>' if fname.endswith(".html")
                    else f'<img src="{fname}" style="max-width:100%">')
    if rep.skipped:
        rows.append("<h2>not drawn</h2><ul>" + "".join(f"<li><b>{html.escape(k)}</b>: {html.escape(v)}</li>"
                                                         for k, v in rep.skipped.items()) + "</ul>")
    path = out / "index.html"
    path.write_text("<!doctype html><meta charset='utf-8'><body style='font-family:sans-serif;max-width:1100px;margin:2em auto'>"
                    + "\n".join(rows), encoding="utf-8")
    return path

