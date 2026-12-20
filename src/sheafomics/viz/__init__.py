"""sheafomics.viz: optional, independent visualisation layer for sheafomics.

The package only *reads* results of the analytical core (``compare_groups``, ``compare_scans``, ``Dataset``, ``Sheaf``,
``MapSheaf``, ...). The core never imports it, and every drawing function imports Matplotlib or Plotly on demand, so

* ``import sheafomics`` and ``import sheafomics.viz`` work without either library;
* the table-building functions (``compute_energy_tables``, ``compute_spectral_tables``, ``bootstrap_scan``,
  ``build_multilayer_network``, ...) never need them;
* a drawing function without its library raises :class:`MissingDependencyError` with the pip command to run.

Install the back-ends with ``pip install 'sheafomics[viz]'`` (both), ``'sheafomics[plot]'`` (Matplotlib) or
``'sheafomics[plotly]'`` (Plotly).
"""
from __future__ import annotations

from .. import __version__                                       # noqa: F401  (viz ships with the package)
from ._backends import (MissingDependencyError, available_backends, has_matplotlib, has_plotly, require_matplotlib,
                        require_plotly, resolve_backend)
from ._common import C_OTH, C_REF, LAYER_COLORS, save_figure, close_figure
from .design import plot_sheaf_design, sheaf_design_table
from .density import ScanBootstrap, bootstrap_scan, plot_scan_with_ci
from .energy import (EnergyTables, compute_energy_tables, plot_energy_report, plot_gene_layer_energy, plot_gene_ranking,
                     plot_group_energy, plot_sample_gene_energy)
from .hodge import hodge_table, plot_hodge
from .modules import plot_modules
from .multigroup import multigroup_distance_matrix, plot_multigroup
from .network import MultilayerNetwork, build_multilayer_network, plot_multilayer_network
from .null import permutation_null_table, plot_permutation_null
from .overview import DataOverview, compute_data_overview, plot_data_overview
from .relations import plot_relation_ranking, plot_relation_volcano, plot_weight_scatter, rank_relations
from .report import SECTIONS, VizReport, write_viz_report
from .restriction import (EdgeMaps, compare_restriction_maps, edges_from_mapsheaf, plot_restriction_maps, principal_angles,
                          rank_restriction_edges)
from .spectral import (SpectralTables, compute_spectral_tables, plot_cohomology, plot_eigenvectors, plot_global_sections,
                       plot_spectra, plot_spectral_report)
from .wgcna import plot_wgcna_comparison

__all__ = [
    # back-ends
    "MissingDependencyError", "available_backends", "has_matplotlib", "has_plotly", "require_matplotlib", "require_plotly",
    "resolve_backend", "save_figure", "close_figure", "C_REF", "C_OTH", "LAYER_COLORS",
    # multi-layer network
    "MultilayerNetwork", "build_multilayer_network", "plot_multilayer_network",
    # restriction maps
    "EdgeMaps", "principal_angles", "edges_from_mapsheaf", "compare_restriction_maps", "rank_restriction_edges",
    "plot_restriction_maps",
    # energy
    "EnergyTables", "compute_energy_tables", "plot_gene_layer_energy", "plot_sample_gene_energy", "plot_group_energy",
    "plot_gene_ranking", "plot_energy_report",
    # spectra and cohomology
    "SpectralTables", "compute_spectral_tables", "plot_spectra", "plot_eigenvectors", "plot_global_sections",
    "plot_cohomology", "plot_spectral_report",
    # density scan with bootstrap CIs
    "ScanBootstrap", "bootstrap_scan", "plot_scan_with_ci",
    # relations, data overview, multi-group, modules, WGCNA baseline, Hodge, design, report
    "rank_relations", "plot_relation_volcano", "plot_weight_scatter", "plot_relation_ranking",
    "DataOverview", "compute_data_overview", "plot_data_overview",
    "multigroup_distance_matrix", "plot_multigroup", "plot_modules", "plot_wgcna_comparison",
    "hodge_table", "plot_hodge", "write_viz_report", "VizReport", "SECTIONS", "plot_sheaf_design", "sheaf_design_table",
    # permutation nulls (need compare_groups(..., keep_null=True))
    "permutation_null_table", "plot_permutation_null",
]
