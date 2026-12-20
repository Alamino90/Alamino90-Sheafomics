"""Shared constants and small helpers of ``sheafomics.viz`` (no plotting library needed)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..compare import fdr_bh

__all__ = ["C_REF", "C_OTH", "LAYER_COLORS", "resolve_groups", "two_group_labels", "fdr_bh", "neg_log10", "save_figure",
           "close_figure", "figure_kind"]

C_REF, C_OTH = "#0072B2", "#D55E00"                                   # Okabe-Ito blue / vermillion: colour-blind safe
LAYER_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#7f7f7f"]


def two_group_labels(groups) -> list:
    """Sorted labels of a two-group sample annotation (``None`` or a different number of groups raises ``ValueError``)."""
    if groups is None:
        raise ValueError("data needs group labels")
    labels = sorted(pd.Series(groups).unique(), key=str)
    if len(labels) != 2:
        raise ValueError(f"exactly two groups required, found {labels}")
    return labels


def resolve_groups(labels, reference: str | None = None) -> tuple:
    """``(reference, other)`` with the same default as ``compare_groups`` (``"Normal"`` if present, else the first label)."""
    labels = sorted(labels, key=str)
    ref = reference if reference is not None else ("Normal" if "Normal" in labels else labels[0])
    if ref not in labels:
        raise ValueError(f"reference {ref!r} not among {labels}")
    return ref, [g for g in labels if g != ref][0]


def neg_log10(p, floor: float = 1e-300) -> np.ndarray:
    """``-log10(p)`` with ``p`` clipped to ``[floor, 1]`` (NaN stays NaN)."""
    p = np.asarray(p, float)
    return -np.log10(np.clip(p, floor, 1.0))


def figure_kind(fig) -> str:
    """``"matplotlib"``, ``"plotly"`` or ``"unknown"`` without importing either library."""
    mod = type(fig).__module__
    return "matplotlib" if mod.startswith("matplotlib") else "plotly" if mod.startswith("plotly") else "unknown"


def save_figure(fig, path, dpi: int = 150, include_plotlyjs: str = "cdn") -> str:
    """Write a Matplotlib figure as an image or a Plotly figure as ``.html`` (other Plotly extensions need ``kaleido``)."""
    path = str(path)
    kind = figure_kind(fig)
    if kind == "matplotlib":
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    elif kind == "plotly":
        if path.lower().endswith((".html", ".htm")):
            fig.write_html(path, include_plotlyjs=include_plotlyjs)
        else:
            fig.write_image(path)                                                  # needs the optional kaleido package
    else:
        raise TypeError(f"cannot save an object of type {type(fig).__name__}")
    return path


def close_figure(fig) -> None:
    """Release a Matplotlib figure from pyplot's registry (no-op for other objects); use it in loops and batch jobs."""
    if figure_kind(fig) == "matplotlib":
        import matplotlib.pyplot as plt
        plt.close(fig)
