"""Ready-made sheaf templates: the multi-layer 'central dogma' template, matrix maps and signed co-expression."""
from __future__ import annotations

from .sheaf import Sheaf

# (source layer, target layer, prior sign) inside one gene's stalk
DEFAULT_WITHIN = (("CNV", "RNA", +1), ("METH", "RNA", -1), ("RNA", "PROT", +1))


def central_dogma(stalks: dict[str, list[str]], edges, within=DEFAULT_WITHIN,
                  shared=("RNA", "PROT")) -> Sheaf:
    """Multi-layer sheaf with variable stalks.

    Parameters
    ----------
    stalks : ``{node: [layers present]}`` (nothing is imputed; missing layers are absent)
    edges  : iterable of ``(node_u, node_v, sign)`` with the prior sign (+1 / -1)
    within : within-gene links ``(source_layer, target_layer, sign)``; skipped if a layer is absent
    shared : layers compared across a graph edge (only if both nodes have them)

    Within-gene links become half-edge constraints; each graph edge yields one relation per
    shared layer. Every relation is later weighted by ``|corr|`` from data (``Sheaf.fit_weights``).
    """
    sh = Sheaf(stalks)
    for node in stalks:
        for src, tgt, sg in within:
            sh.add_within(node, src, tgt, sg)
    for u, v, sg in edges:
        n = sh.add_between(u, v, sg, shared)
        if n == 0:
            raise ValueError(f"edge {u}-{v} shares none of the layers {tuple(shared)}")
    return sh


def signed_coexpression(data, layer: str = "RNA", density: float = 0.10, method: str = "spearman",
                        min_abs: float = 0.0) -> tuple:
    """Single-layer signed sheaf with edges and signs taken from the data (pooled samples).

    Keeps the strongest ``density`` fraction of gene pairs by ``|corr|`` (ties at the cut-off are cut in pair order) and uses
    ``sign(corr)`` as the prior sign. Returns ``(sheaf, edges)``. Caution: choosing edges and signs from the same
    samples that are later compared biases the comparison towards consistency; for a fair test
    fix the structure on independent data or on the pooled data of both groups (as done here).
    """
    import numpy as np
    sub = data.X.xs(layer, axis=1, level=1)
    if sub.shape[1] < 3:
        raise ValueError("need at least 3 nodes with this layer")
    R = sub.corr(method=method)
    names = list(R.columns)
    iu = np.triu_indices(len(names), 1)
    a = np.nan_to_num(R.to_numpy()[iu])
    from .normalise import strongest_fraction_mask
    keep, _ = strongest_fraction_mask(np.abs(a), density)          # ties at the cut-off are cut in pair order
    keep &= np.abs(a) > min_abs
    edges = [(names[i], names[j], 1 if v >= 0 else -1)
             for i, j, v, k in zip(iu[0], iu[1], a, keep) if k]
    if not edges:
        raise ValueError("no edges selected; increase density or lower min_abs")
    used = {x for u, v, _ in edges for x in (u, v)}          # isolated nodes carry no relation: drop them
    sh = Sheaf({n: [layer] for n in names if n in used})
    for u, v, sg in edges:
        sh.add_between(u, v, sg, (layer,))
    return sh, edges


def matrix_maps(stalks: dict[str, list[str]], edges, method: str = "cca", layers=None, n_components=None,
                ridge: float = 1e-6, within=DEFAULT_WITHIN):
    """Sheaf whose graph-edge maps are *estimated matrix maps* (CCA, regression or Procrustes).

    Every edge ``(u, v[, sign])`` relates the chosen ``layers`` of u to those of v (default: all layers of each
    node); the prior sign is not used (the maps are estimated). Within-node scalar relations (``within``) are added as
    in :func:`central_dogma`. Returns a :class:`sheafomics.MapSheaf`.
    """
    from .mapsheaf import MapSheaf
    sh = MapSheaf(stalks)
    for node in stalks:
        for src, tgt, sg in within:
            sh.add_within(node, src, tgt, sg)
    for e in edges:
        u, v = e[0], e[1]
        lu = [x for x in layers if x in stalks[u]] if layers else None
        lv = [x for x in layers if x in stalks[v]] if layers else None
        if layers and (not lu or not lv):
            raise ValueError(f"edge {u}-{v}: none of the layers {list(layers)} exist for both nodes")
        sh.add_edge(u, v, method, lu, lv, n_components, ridge)
    return sh


TEMPLATES = ("central_dogma", "signed_coexpression", "matrix_maps")


def build_template(name: str, data, edges=None, options: dict | None = None) -> Sheaf:
    """Build a sheaf from a template name and options (used by the config runner)."""
    options = dict(options or {})
    if name == "central_dogma":
        if not edges:
            raise ValueError("template 'central_dogma' needs an edge table with signs")
        within = tuple((s, t, int(g)) for s, t, g in options.get("within", DEFAULT_WITHIN))
        shared = tuple(options.get("shared", ("RNA", "PROT")))
        return central_dogma(data.stalks, edges, within, shared)
    if name == "matrix_maps":
        if not edges:
            raise ValueError("template 'matrix_maps' needs an edge table")
        within = tuple((s_, t_, int(g)) for s_, t_, g in options.get("within", DEFAULT_WITHIN))
        return matrix_maps(data.stalks, edges, options.get("method", "cca"), options.get("layers"),
                           options.get("n_components"), float(options.get("ridge", 1e-6)), within)
    if name == "signed_coexpression":
        return signed_coexpression(data, options.get("layer", "RNA"), options.get("density", 0.10),
                                   options.get("method", "spearman"), options.get("min_abs", 0.0))[0]
    raise ValueError(f"unknown template {name!r}; choose from {TEMPLATES}")
