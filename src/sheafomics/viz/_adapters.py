"""The only place where ``sheafomics.viz`` looks inside core objects.

The visualisations need things the public core API does not expose directly: which two coordinates a relation row joins,
which rows belong to a matrix-valued edge, how a ``MapSheaf`` was specified. They are read here, by duck typing, from
``Sheaf`` and ``MapSheaf`` (``relations``, ``coords``, ``row_pairs()``, ``_within``, ``_edges``). If a future core release
changes those internals, this file is the only one that has to follow.
"""
from __future__ import annotations

__all__ = ["is_map_sheaf", "row_endpoints", "genes_and_layers", "stalks_of", "map_edge_specs", "n_rows"]


def is_map_sheaf(sheaf) -> bool:
    """``True`` for a ``MapSheaf`` (matrix-valued maps), ``False`` for an ordinary scalar ``Sheaf``."""
    return hasattr(sheaf, "add_edge")


def n_rows(sheaf) -> int:
    return int(sheaf.n_rows) if is_map_sheaf(sheaf) else len(sheaf.relations)


def row_endpoints(sheaf, map_unit=None) -> list:
    """One ``(a, b)`` pair per relation row (same order as ``compare_groups(...).relations``).

    An endpoint is ``(gene, layer)``. For the rows of a matrix map the endpoints are ``(gene, map_unit)``: ``None`` marks a
    "gene hub" (network drawing), a string such as ``"(map)"`` makes the endpoint an ordinary labelled unit (energy tables).
    """
    if not is_map_sheaf(sheaf):
        return [(tuple(r.a), tuple(r.b)) for r in sheaf.relations]
    c = sheaf.coords
    ends = [(tuple(c[w[0]]), tuple(c[w[1]])) for w in sheaf._within]
    return ends + [((p[0], map_unit), (p[1], map_unit)) for p in sheaf.row_pairs()[len(sheaf._within):]]


def stalks_of(sheaf) -> dict:
    """``{gene: [layers]}`` in coordinate order."""
    out: dict = {}
    for g, l in sheaf.coords:
        out.setdefault(g, []).append(l)
    return out


def genes_and_layers(sheaf) -> tuple:
    """``(genes, layers)`` in order of first appearance."""
    return (list(dict.fromkeys(g for g, _ in sheaf.coords)), list(dict.fromkeys(l for _, l in sheaf.coords)))


def map_edge_specs(sheaf) -> list:
    """Edge specifications of a ``MapSheaf``: dicts with u, v, method, layers_u, layers_v, n_components, ridge."""
    if not hasattr(sheaf, "_edges"):
        raise ValueError("expected a MapSheaf (matrix_maps(...)); pass edges=[(u, v), ...] for other sheaves")
    return [dict(u=e.u, v=e.v, method=e.method, layers_u=[sheaf.coords[i][1] for i in e.iu],
                 layers_v=[sheaf.coords[i][1] for i in e.iv], n_components=e.k, ridge=e.ridge) for e in sheaf._edges]
