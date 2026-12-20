"""Config-driven runs: read a YAML/JSON file, build everything, compare, write a report.

Example (JSON; YAML works if PyYAML is installed)::

    {"data": {"layers": {"RNA": "rna.csv", "PROT": "prot.csv"}, "samples": "samples.csv",
              "genes_in": "auto", "on_missing_node": "error"},
     "edges": "edges.csv",
     "template": "central_dogma",
     "template_options": {"within": [["CNV","RNA",1],["METH","RNA",-1],["RNA","PROT",1]],
                          "shared": ["RNA","PROT"]},
     "weights": {"rule": "abs", "corr": "pearson", "standardise": "z"},
     "compare": {"reference": "Normal", "permutations": 1000, "seed": 0, "relation_tests": true,
                 "center": true},
     "scan": {"layer": "RNA", "densities": [0.02, 0.05, 0.1, 0.2], "permutations": 200, "center": true},
     "output": "results"}

Relative paths are resolved against the folder of the config file.
``sheafomics run`` uses ``template``/``compare``; ``sheafomics scan`` uses ``scan`` (no template needed).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .compare import ComparisonResult, compare_groups
from .data import Dataset
from .diagnostics import diagnose
from .io import file_hashes, load_edges, load_groups, load_layers
from .normalise import WEIGHT_RULES
from .report import write_report, write_scan_report
from .scan import DEFAULT_DENSITIES, METRICS, ScanResult, compare_scans
from .sheaf import Sheaf
from .templates import TEMPLATES, build_template

DEFAULTS = {
    "data": {"genes_in": "columns", "group_column": "group", "id_column": "id", "on_missing_node": "error"},
    "weights": {"rule": "abs", "corr": "pearson", "standardise": "z"},
    "compare": {"reference": None, "permutations": 1000, "seed": 0, "relation_tests": True, "center": True},
    "scan": {"layer": None, "method": "spearman", "rule": "abs", "densities": list(DEFAULT_DENSITIES),
             "metrics": ["gap", "trace", "components"], "permutations": 200, "seed": 0, "loops": False,
             "reference": None, "center": True},
    "modules": {"layer": None, "method": "tom", "n_modules": None, "power": 6.0, "min_size": 5, "corr": "pearson",
                "trait_method": "pearson"},
    "template_options": {},
}


def load_config(path) -> dict:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as e:
            raise ImportError("PyYAML is needed for YAML configs (pip install pyyaml), or use JSON") from e
        cfg = yaml.safe_load(text)
    else:
        cfg = json.loads(text)
    if not isinstance(cfg, dict):
        raise ValueError("config must be a mapping")
    cfg["_base"] = str(path.parent.resolve())
    return cfg


def validate_config(cfg: dict, mode: str = "compare") -> dict:
    """Fill defaults and raise ValueError with a clear message for anything missing or wrong.

    ``mode="scan"`` skips the template/edge requirements."""
    cfg = dict(cfg)
    for key, default in DEFAULTS.items():
        merged = dict(default)
        merged.update(cfg.get(key) or {})
        cfg[key] = merged
    data = cfg["data"]
    if not isinstance(data.get("layers"), dict) or not data["layers"]:
        raise ValueError("config: data.layers must map layer names to files")
    if "samples" not in data:
        raise ValueError("config: data.samples (sample/group table) is required")
    if data["on_missing_node"] not in ("error", "drop"):
        raise ValueError("config: data.on_missing_node must be 'error' or 'drop'")
    if mode == "modules":
        mo = cfg["modules"]
        if mo["method"] not in ("tom", "spectral") or mo["corr"] not in ("pearson", "spearman"):
            raise ValueError("config: modules.method must be 'tom' or 'spectral'; modules.corr 'pearson' or 'spearman'")
        return cfg
    if mode == "scan":
        sc = cfg["scan"]
        if int(sc["permutations"]) < 20:
            raise ValueError("config: scan.permutations must be at least 20")
        if not all(0 < float(p) <= 1 for p in sc["densities"]) or len(sc["densities"]) < 2:
            raise ValueError("config: scan.densities needs at least 2 values in (0, 1]")
        bad = [m for m in sc["metrics"] if m not in METRICS]
        if bad:
            raise ValueError(f"config: scan.metrics {bad} not in {METRICS}")
        if sc["method"] not in ("pearson", "spearman"):
            raise ValueError("config: scan.method must be 'pearson' or 'spearman'")
        if not (isinstance(sc["center"], bool) or sc["center"] in ("mean", "standardise")):
            raise ValueError("config: scan.center must be true, false, \"mean\" or \"standardise\"")
        return cfg
    if cfg.get("template") not in TEMPLATES:
        raise ValueError(f"config: template must be one of {TEMPLATES}, got {cfg.get('template')!r}")
    if cfg["template"] in ("central_dogma", "matrix_maps") and not cfg.get("edges"):
        raise ValueError(f"config: template '{cfg['template']}' needs 'edges' (a table with source, target"
                         f"{', sign' if cfg['template'] == 'central_dogma' else ''})")
    if cfg["template"] == "matrix_maps" and cfg["template_options"].get("method", "cca") not in ("cca", "regression", "procrustes"):
        raise ValueError("config: template_options.method must be 'cca', 'regression' or 'procrustes'")
    if cfg["weights"]["rule"] not in WEIGHT_RULES:
        raise ValueError(f"config: weights.rule must be one of {WEIGHT_RULES}")
    if cfg["weights"]["corr"] not in ("pearson", "spearman"):
        raise ValueError("config: weights.corr must be 'pearson' or 'spearman'")
    if cfg["weights"]["standardise"] not in ("z", "robust", "none"):
        raise ValueError("config: weights.standardise must be 'z', 'robust' or 'none'")
    if int(cfg["compare"]["permutations"]) < 20:
        raise ValueError("config: compare.permutations must be at least 20")
    if not (isinstance(cfg["compare"]["center"], bool) or cfg["compare"]["center"] in ("mean", "standardise")):
        raise ValueError("config: compare.center must be true, false, \"mean\" or \"standardise\"")
    return cfg


@dataclass
class RunOutput:
    cfg: dict
    data: Dataset
    sheaf: Sheaf | None = None
    result: ComparisonResult | None = None
    outdir: Path | None = None


@dataclass
class ScanOutput:
    cfg: dict
    result: ScanResult
    outdir: Path | None = None


def _resolve(cfg, x):
    base = Path(cfg.get("_base", "."))
    return Path(x) if Path(x).is_absolute() else base / x


def prepare_data(cfg: dict, mode: str = "compare", standardise: bool = True) -> tuple:
    """Load files and build the Dataset. Returns ``(cfg, data, edges_df)``."""
    cfg = validate_config(cfg, mode)
    d = cfg["data"]
    edges_df = None
    if cfg.get("edges"):
        edges_df = load_edges(_resolve(cfg, cfg["edges"]),
                              require_sign=(mode == "compare" and cfg.get("template") == "central_dogma"))
    known = set(edges_df["source"]) | set(edges_df["target"]) if edges_df is not None else None
    layers = load_layers(d["layers"], d["genes_in"], known, cfg.get("_base", "."))
    groups = load_groups(_resolve(cfg, d["samples"]), d["id_column"], d["group_column"])
    common = None
    for df in layers.values():
        common = df.index if common is None else common.intersection(df.index)
    if len(common) == 0:
        raise ValueError("the layer files share no sample ids")
    missing_samples = set(common) - set(groups.index)
    if missing_samples:
        raise ValueError(f"{len(missing_samples)} samples have no group label, e.g. {sorted(missing_samples)[:3]}")
    data = Dataset.from_layers(layers, groups=groups)
    if standardise:
        data, _ = data.standardise(cfg["weights"]["standardise"])
    return cfg, data, edges_df


def prepare(cfg: dict) -> tuple:
    """Load files, standardise, build the sheaf. Returns ``(cfg, data, sheaf)``."""
    cfg, data, edges_df = prepare_data(cfg, "compare")
    edge_list = None
    if edges_df is not None:
        nodes = set(data.stalks)
        unknown = sorted((set(edges_df["source"]) | set(edges_df["target"])) - nodes)
        if unknown:
            if cfg["data"]["on_missing_node"] == "error":
                raise ValueError(f"edge table mentions nodes without data: {unknown[:5]}"
                                 f"{' ...' if len(unknown) > 5 else ''} (set data.on_missing_node='drop' to skip them)")
            edges_df = edges_df[edges_df["source"].isin(nodes) & edges_df["target"].isin(nodes)]
        sign = edges_df["sign"] if "sign" in edges_df else [1] * len(edges_df)
        edge_list = list(zip(edges_df["source"], edges_df["target"], sign))
    sheaf = build_template(cfg["template"], data, edge_list, cfg["template_options"])
    return cfg, data, sheaf


def run_config(cfg_or_path, outdir=None) -> RunOutput:
    cfg = load_config(cfg_or_path) if isinstance(cfg_or_path, (str, Path)) else cfg_or_path
    cfg, data, sheaf = prepare(cfg)
    c = cfg["compare"]
    res = compare_groups(sheaf, data, reference=c["reference"], rule=cfg["weights"]["rule"],
                         corr=cfg["weights"]["corr"], n_perm=int(c["permutations"]), seed=int(c["seed"]),
                         relation_tests=bool(c["relation_tests"]), center=c["center"])
    out = outdir or cfg.get("output")
    path = None
    if out:
        files = [_resolve(cfg, f) for f in cfg["data"]["layers"].values()] + [_resolve(cfg, cfg["data"]["samples"])]
        if cfg.get("edges"):
            files.append(_resolve(cfg, cfg["edges"]))
        path = write_report(res, sheaf, _resolve(cfg, out), {k: v for k, v in cfg.items() if not k.startswith("_")},
                            notes=diagnose(data, sheaf), inputs=file_hashes(files))
    return RunOutput(cfg, data, sheaf, res, path)


def run_scan(cfg_or_path, outdir=None) -> ScanOutput:
    """Threshold-free comparison from a config (uses the ``scan`` section; no template needed)."""
    cfg = load_config(cfg_or_path) if isinstance(cfg_or_path, (str, Path)) else cfg_or_path
    cfg, data, _ = prepare_data(cfg, "scan", standardise=False)
    sc = cfg["scan"]
    layer = sc["layer"] or next(iter(cfg["data"]["layers"]))
    cols = [c for c in data.X.columns if c[1] == layer]
    if not cols:
        raise ValueError(f"layer {layer!r} not found in the data")
    X = data.X[cols]
    X.columns = [c[0] for c in cols]
    res = compare_scans(X, data.groups, densities=[float(p) for p in sc["densities"]], method=sc["method"],
                        rule=sc["rule"], metrics=tuple(sc["metrics"]), n_perm=int(sc["permutations"]),
                        seed=int(sc["seed"]), reference=sc["reference"], loops=bool(sc["loops"]),
                        center=sc["center"])
    out = outdir or cfg.get("output")
    path = write_scan_report(res, _resolve(cfg, out) if out else None, layer) if out else None
    return ScanOutput(cfg, res, path)


@dataclass
class ModulesOutput:
    cfg: dict
    labels: object
    eigengenes: object
    membership: object
    trait_table: object
    outdir: Path | None = None


def run_modules(cfg_or_path, outdir=None) -> ModulesOutput:
    """WGCNA-style summary from a config: modules, eigengenes, kME and module-trait correlations.

    Traits are the numeric columns of the samples table (other than the id) plus one 0/1 column per group."""
    import pandas as pd
    from .modules import detect_modules, module_eigengenes, module_membership, module_trait
    from .report import write_module_report
    cfg = load_config(cfg_or_path) if isinstance(cfg_or_path, (str, Path)) else cfg_or_path
    cfg, data, _ = prepare_data(cfg, "modules", standardise=False)
    mo = cfg["modules"]
    layer = mo["layer"] or next(iter(cfg["data"]["layers"]))
    cols = [c for c in data.X.columns if c[1] == layer]
    if not cols:
        raise ValueError(f"layer {layer!r} not found in the data")
    X = data.X[cols].copy()
    X.columns = [c[0] for c in cols]
    labels = detect_modules(X, mo["method"], mo["n_modules"], float(mo["power"]), int(mo["min_size"]), mo["corr"])
    eig = module_eigengenes(X, labels)
    kme = module_membership(X, labels, eig)
    samples = pd.read_csv(_resolve(cfg, cfg["data"]["samples"]))
    samples.index = samples[cfg["data"]["id_column"]].astype(str)
    traits = samples.drop(columns=[cfg["data"]["id_column"]]).select_dtypes("number").copy()
    for g in sorted(data.groups.unique()):
        traits[f"group={g}"] = (data.groups == g).astype(float).reindex(traits.index)
    mt = module_trait(eig, traits, mo["trait_method"])
    out = outdir or cfg.get("output")
    path = write_module_report(labels, eig, kme, mt, _resolve(cfg, out), layer) if out else None
    return ModulesOutput(cfg, labels, eig, kme, mt, path)
