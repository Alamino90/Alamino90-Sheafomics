"""Matplotlib helpers shared by the static figures. Imported lazily, only by functions that draw."""
from __future__ import annotations

import numpy as np

from ._backends import require_matplotlib

__all__ = ["plt", "heatmap", "luminance_text_colour"]

plt = require_matplotlib("static figures")


def luminance_text_colour(rgba) -> str:
    """White text on dark cells, black on light ones."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else "black"


def heatmap(ax, M, rows, cols, *, cmap: str, vmin: float, vmax: float, title: str = "", annotate: bool = False,
            fmt: str = ".2g", max_annotate: int = 150, fontsize: float = 8, rotation: int = 45):
    """Heatmap with grey cells for NaN, tick labels, optional readable annotations. Returns the image."""
    import matplotlib
    from matplotlib.colors import Normalize
    cm = matplotlib.colormaps[cmap].with_extremes(bad="#eeeeee")                  # NaN cells (absent layers) in light grey
    A = np.asarray(M, float)
    im = ax.imshow(np.ma.masked_invalid(A), cmap=cm, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=rotation, ha="right" if rotation else "center", fontsize=fontsize)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=fontsize)
    if title:
        ax.set_title(title, fontsize=fontsize + 1)
    if annotate and A.size <= max_annotate:
        norm = Normalize(vmin, vmax)
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                if np.isfinite(A[i, j]):
                    ax.text(j, i, format(A[i, j], fmt), ha="center", va="center", fontsize=max(fontsize - 1.5, 5),
                            color=luminance_text_colour(cm(norm(A[i, j]))))
    return im
