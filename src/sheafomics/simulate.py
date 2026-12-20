"""Synthetic 7-gene apoptosis study with known (planted) perturbations.

Normal vs Disease. In Disease: TP53 deletion and a weakened TP53->BAX link, MCL1 amplification,
CASP8 promoter methylation and BAX protein decoupled from its mRNA. ``effect`` scales all of
these; ``effect=0`` gives two identical groups (a null simulation for false-positive checks).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import Dataset
from .sheaf import Sheaf
from .templates import DEFAULT_WITHIN, central_dogma

GENES = ["TP53", "BAX", "BCL2", "MCL1", "CASP8", "CASP3", "XIAP"]
STALKS = {"TP53": ["CNV", "RNA", "PROT"], "BAX": ["RNA", "PROT"],
          "BCL2": ["METH", "RNA", "PROT"], "MCL1": ["CNV", "RNA", "PROT"],
          "CASP8": ["METH", "RNA"], "CASP3": ["RNA", "PROT"], "XIAP": ["CNV", "RNA"]}
EDGES = [("TP53", "BAX", +1), ("TP53", "BCL2", -1), ("BAX", "BCL2", -1), ("MCL1", "BAX", -1),
         ("BCL2", "MCL1", +1), ("BAX", "CASP3", +1), ("CASP8", "CASP3", +1), ("XIAP", "CASP3", -1)]
PLANTED = ("TP53-BAX [RNA]", "TP53: CNV->RNA", "MCL1: CNV->RNA", "BAX: RNA->PROT",
           "CASP8: METH->RNA")


@dataclass
class SimulatedStudy:
    data: Dataset
    stalks: dict
    edges: list
    truth: tuple

    def sheaf(self) -> Sheaf:
        return central_dogma(self.stalks, self.edges, DEFAULT_WITHIN)


def _group(disease: bool, m: int, rng: np.random.Generator, effect: float, parts=None) -> pd.DataFrame:
    parts = {"tp53", "mcl1", "casp8", "bax"} if parts is None else set(parts)
    n = len(GENES)
    gi = {g: i for i, g in enumerate(GENES)}
    kappa = {(u, v): 1.0 for u, v, _ in EDGES}
    if disease and "tp53" in parts:
        kappa[("TP53", "BAX")] = 1.0 - 0.95 * effect
    Lam = 0.5 * np.eye(n)                                   # precision of the RNA field
    for u, v, s in EDGES:
        b = np.zeros(n); b[gi[u]], b[gi[v]] = 1.0, -s
        Lam += kappa[(u, v)] * np.outer(b, b)
    cnv = rng.normal(0.0, 0.15, (m, n))
    meth = rng.normal(0.2, 0.05, (m, n))
    ev = [rng.random(m) < 0.6, rng.random(m) < 0.5, rng.random(m) < 0.6]   # drawn in both groups
    if disease and "tp53" in parts:
        cnv[:, gi["TP53"]] -= 2.0 * effect * ev[0]
    if disease and "mcl1" in parts:
        cnv[:, gi["MCL1"]] += 2.0 * effect * ev[1]
    if disease and "casp8" in parts:
        meth[:, gi["CASP8"]] += 0.6 * effect * ev[2]
    meth = np.clip(meth, 0.0, 1.0)
    dose = np.zeros((m, n))
    for g in GENES:
        if "CNV" in STALKS[g]:
            dose[:, gi[g]] += cnv[:, gi[g]]
        if "METH" in STALKS[g]:
            dose[:, gi[g]] -= 4.0 * (meth[:, gi[g]] - 0.2)
    xi = rng.multivariate_normal(np.zeros(n), Lam, size=m)
    rna = (xi + dose) @ np.linalg.inv(Lam)                  # perturbations propagate to neighbours
    gamma = {g: 0.8 for g in GENES}
    if disease and "bax" in parts:
        gamma["BAX"] = 0.8 - 0.7 * effect
    prot = np.column_stack([gamma[g] * rna[:, gi[g]] for g in GENES]) + 0.5 * rng.normal(size=(m, n))
    layer = {"CNV": cnv, "METH": meth, "RNA": rna, "PROT": prot}
    cols = [(g, l) for g in GENES for l in STALKS[g]]
    return pd.DataFrame({c: layer[c[1]][:, gi[c[0]]] for c in cols},
                        columns=pd.MultiIndex.from_tuples(cols))


def simulate_apoptosis(m: int = 200, seed: int = 0, effect: float = 1.0) -> SimulatedStudy:
    """Simulate ``m`` Normal and ``m`` Disease samples."""
    if m < 5:
        raise ValueError("m must be at least 5")
    rng = np.random.default_rng(seed)
    normal = _group(False, m, rng, effect)
    disease = _group(True, m, rng, effect)
    X = pd.concat([normal, disease], ignore_index=True)
    X.index = [f"N{i:03d}" for i in range(m)] + [f"D{i:03d}" for i in range(m)]
    groups = pd.Series(["Normal"] * m + ["Disease"] * m, index=X.index, name="group")
    return SimulatedStudy(Dataset(X, groups), {g: list(l) for g, l in STALKS.items()},
                          list(EDGES), PLANTED)


def write_example(outdir, m: int = 100, seed: int = 0, effect: float = 1.0) -> str:
    """Write the synthetic study as files (layer CSVs, edges, samples, config) and return the config path."""
    import json
    from pathlib import Path
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    study = simulate_apoptosis(m=m, seed=seed, effect=effect)
    X = study.data.X
    files = {}
    for layer in ("RNA", "PROT", "CNV", "METH"):
        sub = X.xs(layer, axis=1, level=1)
        sub.index.name = "sample"
        sub.to_csv(out / f"{layer.lower()}.csv")
        files[layer] = f"{layer.lower()}.csv"
    pd.DataFrame(study.edges, columns=["source", "target", "sign"]).to_csv(out / "edges.csv", index=False)
    pd.DataFrame({"id": X.index, "group": study.data.groups.to_numpy()}).to_csv(out / "samples.csv", index=False)
    cfg = {"data": {"layers": files, "samples": "samples.csv", "genes_in": "auto"},
           "edges": "edges.csv", "template": "central_dogma",
           "template_options": {"within": [list(w) for w in DEFAULT_WITHIN], "shared": ["RNA", "PROT"]},
           "weights": {"rule": "abs", "corr": "pearson", "standardise": "z"},
           "compare": {"reference": "Normal", "permutations": 500, "seed": 0, "relation_tests": True},
           "output": "results"}
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    try:
        import yaml
        (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    except ImportError:
        pass
    return str(out / "config.json")


@dataclass
class RotationStudy:
    """Chain of multi-layer genes whose neighbours are related by a 2-D rotation (RNA, PROT)."""
    data: Dataset
    stalks: dict
    edges: list
    truth: tuple                 # edges whose rotation direction flips in Disease

    def scalar_sheaf(self) -> Sheaf:
        """Same-layer signed relations only (what a scalar sheaf can see)."""
        sh = Sheaf(self.stalks)
        for u, v, sg in self.edges:
            sh.add_between(u, v, sg, ("RNA", "PROT"))
        return sh

    def map_sheaf(self, method: str = "cca"):
        from .templates import matrix_maps
        return matrix_maps(self.stalks, self.edges, method, within=())


def simulate_rotation_chain(m: int = 100, seed: int = 0, n_genes: int = 6, angle: float = 45.0, rho: float = 0.8,
                            flip=(2, 3), flipped: bool = True) -> RotationStudy:
    """Normal vs Disease where only the *direction* of some relations changes.

    ``x_g = rho R(theta_g) x_{g-1} + sqrt(1 - rho^2) noise`` with ``x_g = (RNA, PROT)`` of gene g. Normal has
    ``theta = +angle`` on every edge. In Disease the edges listed in ``flip`` (0-based positions in the chain) use
    ``-angle`` (``flipped=False`` gives a null study). The same-layer correlation ``rho cos(theta)`` is identical for
    +-angle, so a scalar same-layer sheaf has no signal; the cross-layer coupling changes sign.
    """
    if n_genes < 3 or m < 5:
        raise ValueError("need n_genes >= 3 and m >= 5")
    rng = np.random.default_rng(seed)
    th = np.deg2rad(angle)

    def rot(a):
        return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    def group(disease):
        x = [rng.normal(size=(m, 2))]
        for g in range(1, n_genes):
            a = -th if (disease and flipped and (g - 1) in flip) else th
            x.append(rho * x[-1] @ rot(a).T + np.sqrt(1 - rho ** 2) * rng.normal(size=(m, 2)))
        return np.hstack(x)

    names = [f"G{i + 1}" for i in range(n_genes)]
    cols = pd.MultiIndex.from_tuples([(g, ly) for g in names for ly in ("RNA", "PROT")])
    X = pd.concat([pd.DataFrame(group(False), columns=cols), pd.DataFrame(group(True), columns=cols)], ignore_index=True)
    X.index = [f"N{i:03d}" for i in range(m)] + [f"D{i:03d}" for i in range(m)]
    groups = pd.Series(["Normal"] * m + ["Disease"] * m, index=X.index, name="group")
    edges = [(names[i], names[i + 1], +1) for i in range(n_genes - 1)]
    truth = tuple(f"{names[i]}-{names[i + 1]}" for i in flip) if flipped else ()
    return RotationStudy(Dataset(X, groups), {g: ["RNA", "PROT"] for g in names}, edges, truth)


SUBTYPE_TRUTH = {"SubtypeA": ("TP53-BAX [RNA]", "TP53: CNV->RNA", "BAX: RNA->PROT"),
                 "SubtypeB": ("MCL1: CNV->RNA", "CASP8: METH->RNA")}


def simulate_apoptosis_subtypes(m: int = 80, seed: int = 0, effect: float = 1.0) -> SimulatedStudy:
    """Three groups on the 7-gene apoptosis sheaf: Normal; SubtypeA (TP53 loss and BAX decoupling); SubtypeB (MCL1
    amplification and CASP8 methylation). ``SUBTYPE_TRUTH`` lists the relations altered in each subtype."""
    rng = np.random.default_rng(seed)
    frames = [_group(False, m, rng, effect), _group(True, m, rng, effect, {"tp53", "bax"}),
              _group(True, m, rng, effect, {"mcl1", "casp8"})]
    X = pd.concat(frames, ignore_index=True)
    names = ["Normal", "SubtypeA", "SubtypeB"]
    X.index = [f"{n[0]}{n[-1]}{i:03d}" for n in names for i in range(m)]
    groups = pd.Series(np.repeat(names, m), index=X.index, name="group")
    return SimulatedStudy(Dataset(X, groups), {g: list(l) for g, l in STALKS.items()}, list(EDGES),
                          tuple(sum(SUBTYPE_TRUTH.values(), ())))


@dataclass
class ModuleStudy:
    X: pd.DataFrame            # samples x genes
    modules: pd.Series         # true module of each gene (0 = background)
    traits: pd.DataFrame       # numeric traits per sample
    groups: pd.Series          # Normal / Disease


def simulate_module_study(m: int = 120, seed: int = 0, n_modules: int = 3, genes_per_module: int = 20,
                          n_background: int = 15, loading: float = 0.8, trait_effect: float = 0.7,
                          dissolve: int = 1) -> ModuleStudy:
    """Genes in modules driven by latent eigengenes. ``trait1`` follows the eigengene of module 2 (and ``trait2`` is noise);
    in the Disease half the loading of module ``dissolve`` is 0.2 (the module dissolves). Half the samples per group."""
    rng = np.random.default_rng(seed)
    half = m // 2
    groups = pd.Series(["Normal"] * half + ["Disease"] * (m - half), name="group")
    G = n_modules * genes_per_module + n_background
    E = rng.normal(size=(m, n_modules))
    X = rng.normal(size=(m, G)) * np.sqrt(1 - loading ** 2)
    labels = np.zeros(G, int)
    for k in range(n_modules):
        sl = slice(k * genes_per_module, (k + 1) * genes_per_module)
        load = np.full(m, loading)
        if k + 1 == dissolve:
            load[half:] = 0.2
        X[:, sl] += load[:, None] * E[:, [k]] + (np.sqrt(1 - load ** 2) - np.sqrt(1 - loading ** 2))[:, None] * rng.normal(size=(m, genes_per_module))
        labels[sl] = k + 1
    X[:, n_modules * genes_per_module:] = rng.normal(size=(m, n_background))
    idx = [f"S{i:03d}" for i in range(m)]
    genes = [f"g{i:03d}" for i in range(G)]
    traits = pd.DataFrame({"trait1": trait_effect * E[:, min(1, n_modules - 1)] + np.sqrt(1 - trait_effect ** 2) * rng.normal(size=m),
                           "trait2": rng.normal(size=m)}, index=idx)
    return ModuleStudy(pd.DataFrame(X, index=idx, columns=genes), pd.Series(labels, index=genes, name="module"), traits,
                       pd.Series(groups.to_numpy(), index=idx, name="group"))


def simulate_edge_flow(n: int = 14, p: float = 0.35, seed: int = 0, gradient: float = 1.0, curl: float = 0.6,
                       harmonic: float = 0.4):
    """A directed edge flow with a *known* split: gradient (hierarchy) + curl (triangles) + harmonic (large loops).

    Returns ``(complex, flow, true_fractions)``; the parts are orthogonal, so the fractions of
    :func:`sheafomics.hodge_decompose` should reproduce ``true_fractions`` exactly.
    """
    from .topology import clique_complex
    rng = np.random.default_rng(seed)
    A = np.triu((rng.random((n, n)) < p).astype(float), 1)
    cx = clique_complex(A + A.T)
    if cx.n_tris == 0:
        raise ValueError("no triangles; increase p or n")
    D0, D1 = cx.d0.toarray(), cx.d1.toarray()
    g = D0 @ rng.normal(size=n)
    c = D1.T @ rng.normal(size=cx.n_tris)
    c -= D0 @ np.linalg.lstsq(D0, c, rcond=None)[0]                  # keep it orthogonal to gradients
    h = rng.normal(size=cx.n_edges)
    h -= D0 @ np.linalg.lstsq(D0, h, rcond=None)[0]
    h -= D1.T @ np.linalg.lstsq(D1.T, h, rcond=None)[0]
    parts = {"gradient": gradient * g / max(np.linalg.norm(g), 1e-12), "curl": curl * c / max(np.linalg.norm(c), 1e-12),
             "harmonic": harmonic * h / max(np.linalg.norm(h), 1e-12)}
    tot = sum(float(v @ v) for v in parts.values())
    return cx, sum(parts.values()), {k: float(v @ v) / tot for k, v in parts.items()}
