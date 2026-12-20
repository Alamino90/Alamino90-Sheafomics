"""sheafomics: graph and sheaf Laplacians for multi-layer gene networks."""
__version__ = "1.0.0"

from .baselines import (WgcnaComparison, compare_wgcna, pick_soft_threshold, scale_free_fit, soft_threshold_scan,
                        topological_overlap, wgcna_adjacency)
from .cohomology import cellular_cohomology, cohomology, global_sections
from .compare import ComparisonResult, center_within_groups, compare_groups, fdr_bh, permutation_pvalue
from .config import load_config, run_config, run_modules, run_scan, validate_config
from .corr import correlation_matrix
from .data import Dataset
from .diagnostics import diagnose
from .graph import Network
from .maps import cca, procrustes, regression
from .mapsheaf import MapSheaf
from .modules import (adjusted_rand_index, detect_modules, module_eigengenes, module_membership, module_trait)
from .multi import MultiResult, compare_multi
from .normalise import WEIGHT_RULES, Standardiser, transform_weights
from .report import plot_comparison, plot_scan, write_report, write_scan_report
from .sheaf import Fit, Relation, Sheaf, energies_from_fit
from .simulate import (PLANTED, SUBTYPE_TRUTH, ModuleStudy, RotationStudy, SimulatedStudy, simulate_apoptosis,
                       simulate_apoptosis_subtypes, simulate_edge_flow, simulate_module_study, simulate_rotation_chain,
                       write_example)
from .scan import ScanResult, compare_scans, full_weights, spectral_scan, threshold_density
from .stats import auc, spectrum_summary, spectrum_summary_sparse, sym_normalise
from .topology import Complex, betti, clique_complex, hodge_decompose, hodge_laplacians, persistent_l1
from .templates import DEFAULT_WITHIN, TEMPLATES, build_template, central_dogma, matrix_maps, signed_coexpression

__all__ = [
    "compare_multi", "MultiResult", "detect_modules", "module_eigengenes", "module_membership", "module_trait",
    "adjusted_rand_index", "cellular_cohomology", "SUBTYPE_TRUTH", "ModuleStudy",
    "simulate_apoptosis_subtypes", "simulate_module_study", "simulate_edge_flow",
    "diagnose",
    "MapSheaf", "Fit", "energies_from_fit", "cca", "regression", "procrustes", "cohomology", "global_sections",
    "matrix_maps", "RotationStudy", "simulate_rotation_chain", "spectrum_summary_sparse",
    "Network", "Sheaf", "Relation", "Dataset", "Standardiser", "transform_weights", "WEIGHT_RULES",
    "central_dogma", "signed_coexpression", "build_template", "TEMPLATES", "DEFAULT_WITHIN",
    "compare_groups", "permutation_pvalue", "fdr_bh", "ComparisonResult",
    "load_config", "validate_config", "run_config", "plot_comparison", "write_report",
    "simulate_apoptosis", "write_example", "SimulatedStudy", "PLANTED",
    "spectrum_summary", "sym_normalise", "auc",
    "run_scan", "run_modules", "plot_scan", "write_scan_report", "compare_scans", "spectral_scan", "threshold_density",
    "full_weights", "ScanResult", "Complex", "clique_complex", "betti", "hodge_laplacians", "hodge_decompose",
    "persistent_l1",
    "center_within_groups", "correlation_matrix",
    "compare_wgcna", "WgcnaComparison", "wgcna_adjacency", "soft_threshold_scan", "pick_soft_threshold",
    "scale_free_fit", "topological_overlap",
]
