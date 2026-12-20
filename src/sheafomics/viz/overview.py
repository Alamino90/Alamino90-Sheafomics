"""Data overview before any test (``sheafomics.viz.overview``).

One figure answers "can I trust the comparison?": group sizes, the fraction of missing values and the change of spread
(log2 SD ratio between the groups) for every gene x layer coordinate, and the concerns of ``sheafomics.diagnose`` as text.
``compute_data_overview`` needs only numpy and pandas.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..diagnostics import diagnose
from ._backends import require_matplotlib
from ._common import C_OTH, C_REF, LAYER_COLORS, resolve_groups

__all__ = ["DataOverview", "compute_data_overview", "plot_data_overview"]


@dataclass
class DataOverview:
    group_sizes: pd.Series
    missing: pd.DataFrame            # genes x layers: fraction of missing values (NaN = coordinate not measured)
    spread: pd.DataFrame             # genes x layers: log2 SD ratio (other / reference, or max / min for >2 groups)
    spread_signed: bool              # True for two groups (sign says which group is more variable)
    labels: tuple = ()               # (reference, other) when there are two groups
    notes: list = field(default_factory=list)


def _grid(s: pd.Series, genes: list, layers: list) -> pd.DataFrame:
    return s.unstack(level=1).reindex(index=genes, columns=layers)


def compute_data_overview(data, sheaf=None, reference: str | None = None, min_group: int = 20,
                          max_missing: float = 0.2) -> DataOverview:
    """Group sizes, missingness and spread change of a ``Dataset`` (``sheaf`` adds the prior-sign check of ``diagnose``)."""
    X, groups = data.X, data.groups
    genes = list(dict.fromkeys(g for g, _ in X.columns))
    layers = list(dict.fromkeys(l for _, l in X.columns))
    sizes = groups.value_counts().sort_index() if groups is not None else pd.Series({"all samples": len(X)})
    miss = _grid(X.isna().mean(), genes, layers)
    spread, signed, labels = pd.DataFrame(np.nan, index=genes, columns=layers), False, ()
    if groups is not None and groups.nunique() >= 2:
        sd = X.groupby(groups.to_numpy()).std(ddof=0).replace(0, np.nan)
        if groups.nunique() == 2:
            ref, oth = resolve_groups(list(sd.index), reference)
            spread, signed, labels = _grid(np.log2(sd.loc[oth] / sd.loc[ref]), genes, layers), True, (ref, oth)
        else:
            spread = _grid(np.log2(sd.max() / sd.min()), genes, layers)
    return DataOverview(sizes, miss, spread, signed, labels, diagnose(data, sheaf, min_group, max_missing))


def plot_data_overview(overview, sheaf=None, save: str | None = None, **kwargs):
    """Four panels: group sizes, missing values, spread change, data concerns. ``overview`` is a ``DataOverview`` or a
    ``Dataset`` (then ``sheaf`` and the keywords of :func:`compute_data_overview` apply)."""
    plt = require_matplotlib("data overview")
    from ._mpl import heatmap
    o = overview if isinstance(overview, DataOverview) else compute_data_overview(overview, sheaf, **kwargs)
    genes, layers = list(o.missing.index), list(o.missing.columns)
    fig, axs = plt.subplots(2, 2, figsize=(11, max(6.0, 0.28 * len(genes) + 3.5)), layout="constrained")
    palette = {o.labels[0]: C_REF, o.labels[1]: C_OTH} if len(o.labels) == 2 else {}
    cols = [palette.get(g, LAYER_COLORS[i % len(LAYER_COLORS)]) for i, g in enumerate(o.group_sizes.index)]
    axs[0, 0].bar([str(i) for i in o.group_sizes.index], o.group_sizes.to_numpy(), color=cols)
    for i, n in enumerate(o.group_sizes.to_numpy()):
        axs[0, 0].text(i, n, str(int(n)), ha="center", va="bottom", fontsize=8)
    axs[0, 0].set_ylabel("samples")
    axs[0, 0].set_title("group sizes", fontsize=9)
    top = max(float(np.nanmax(o.missing.to_numpy())) if o.missing.size else 0.0, 0.05)
    im = heatmap(axs[0, 1], o.missing.to_numpy(), genes, layers, cmap="Reds", vmin=0, vmax=top,
                 title="fraction of missing values", annotate=True, fmt=".0%")
    fig.colorbar(im, ax=axs[0, 1], fraction=0.05, pad=0.02)
    s = o.spread.to_numpy(float)
    v = max(float(np.nanmax(np.abs(s))) if np.isfinite(s).any() else 0.0, 0.1)
    signed = o.spread_signed and len(o.labels) == 2
    title = f"spread change: log2 SD({o.labels[1]}) / SD({o.labels[0]})" if signed else "spread change: log2 max/min SD"
    im = heatmap(axs[1, 0], s, genes, layers, cmap="RdBu_r" if signed else "Reds", vmin=-v if signed else 0, vmax=v, title=title)
    fig.colorbar(im, ax=axs[1, 0], fraction=0.05, pad=0.02)
    axs[1, 1].axis("off")
    text = "\n\n".join(f"- {n}" for n in o.notes) if o.notes else "no data-quality concerns found by sheafomics.diagnose"
    axs[1, 1].text(0.0, 1.0, "data checks (sheafomics.diagnose)\n\n" + _wrap(text, 62), va="top", fontsize=8, family="monospace")
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def _wrap(text: str, width: int) -> str:
    import textwrap
    return "\n".join("\n".join(textwrap.wrap(line, width, subsequent_indent="  ")) if line else "" for line in text.splitlines())
