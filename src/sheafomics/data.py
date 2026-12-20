"""Input container: samples x (node, layer) coordinates.

A *coordinate* is a ``(node, layer)`` pair, for example ``("TP53", "PROT")``.
A node's *stalk* is the list of layers that exist for it, so stalk sizes may differ between
nodes and missing layers need no imputation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .normalise import Standardiser


class Dataset:
    """Measurements for several layers, optionally with a group label per sample.

    Parameters
    ----------
    X : DataFrame
        Samples x coordinates; columns are a two-level ``MultiIndex`` (node, layer).
    groups : Series or array-like, optional
        One label per sample (for example ``"Normal"`` / ``"Disease"``).
    """

    def __init__(self, X: pd.DataFrame, groups=None):
        if not isinstance(X.columns, pd.MultiIndex) or X.columns.nlevels != 2:
            raise ValueError("columns must be a two-level MultiIndex (node, layer)")
        if X.columns.duplicated().any():
            raise ValueError("duplicate (node, layer) columns")
        self.X = X.astype(float)
        if groups is not None:
            groups = pd.Series(groups, index=X.index) if not isinstance(groups, pd.Series) \
                else groups.reindex(X.index)
            if groups.isna().any():
                raise ValueError("every sample needs a group label")
        self.groups = groups

    # ---- construction -------------------------------------------------------------
    @classmethod
    def from_layers(cls, layers: dict[str, pd.DataFrame], groups=None) -> "Dataset":
        """Build from ``{layer_name: samples x nodes DataFrame}``.

        Each layer may cover a different set of nodes. Samples present in *all* layers are kept.
        """
        if not layers:
            raise ValueError("no layers given")
        common = None
        for df in layers.values():
            common = df.index if common is None else common.intersection(df.index)
        if len(common) == 0:
            raise ValueError("layers share no samples")
        parts = []
        for name, df in layers.items():
            sub = df.loc[common].copy()
            sub.columns = pd.MultiIndex.from_product([[str(c) for c in sub.columns], [name]])
            parts.append(sub)
        X = pd.concat(parts, axis=1)
        return cls(X, groups=None if groups is None else pd.Series(groups).reindex(common))

    @classmethod
    def from_anndata(cls, adata, layers: dict, group_key: str | None = None) -> "Dataset":
        """Experimental: build from an AnnData-like object (``.X``, ``.layers``, ``.obs``, ``.var_names``).

        ``layers`` maps a layer name to a key in ``adata.layers`` or to ``None`` for ``adata.X``,
        e.g. ``{"RNA": None, "PROT": "protein"}``. Layers may be sparse. Needs no anndata import.
        """
        import scipy.sparse as sp
        names = [str(v) for v in adata.var_names]
        index = [str(o) for o in adata.obs_names]
        frames = {}
        for name, key in layers.items():
            M = adata.X if key is None else adata.layers[key]
            M = M.toarray() if sp.issparse(M) else np.asarray(M, dtype=float)
            frames[name] = pd.DataFrame(M, index=index, columns=names)
        groups = None if group_key is None else pd.Series(adata.obs[group_key].astype(str).to_numpy(), index=index)
        return cls.from_layers(frames, groups=groups)

    # ---- views --------------------------------------------------------------------
    @property
    def stalks(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for node, layer in self.X.columns:
            out.setdefault(node, []).append(layer)
        return out

    @property
    def n_samples(self) -> int:
        return self.X.shape[0]

    def matrix(self, coords) -> np.ndarray:
        """Numpy array in the order of ``coords`` (list of (node, layer))."""
        missing = [c for c in coords if c not in self.X.columns]
        if missing:
            raise KeyError(f"coordinates missing from data: {missing[:5]}")
        return self.X.reindex(columns=pd.MultiIndex.from_tuples(list(coords))).to_numpy(float)

    def standardise(self, method: str = "z", standardiser: Standardiser | None = None):
        """Return ``(Dataset, Standardiser)``; pass the standardiser back in to reuse parameters."""
        st = standardiser or Standardiser(method).fit(self.X)
        return Dataset(st.transform(self.X), self.groups), st

    def split(self) -> dict:
        if self.groups is None:
            raise ValueError("no group labels")
        return {g: Dataset(self.X.loc[idx], self.groups.loc[idx])
                for g, idx in self.groups.groupby(self.groups).groups.items()}

    def subset(self, mask) -> "Dataset":
        mask = np.asarray(mask, dtype=bool)
        return Dataset(self.X.loc[mask], None if self.groups is None else self.groups.loc[mask])
