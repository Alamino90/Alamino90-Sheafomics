"""Optional plotting back-ends.

``sheafomics.viz`` never imports Matplotlib or Plotly at import time. The helpers here find out which of them is
installed, import them on demand and raise one clear error (:class:`MissingDependencyError`, an ``ImportError``)
that says which extra to install. The numerical parts of the package (tables, rankings, statistics) need neither.
"""
from __future__ import annotations

import importlib
import importlib.util

__all__ = ["MissingDependencyError", "has_matplotlib", "has_plotly", "available_backends", "require_matplotlib",
           "require_plotly", "resolve_backend"]

_INSTALL = {"matplotlib": "pip install 'sheafomics[plot]'   (or: pip install matplotlib)",
            "plotly": "pip install 'sheafomics[plotly]'   (or: pip install plotly)"}


class MissingDependencyError(ImportError):
    """An optional plotting dependency is not installed."""


def _present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def has_matplotlib() -> bool:
    return _present("matplotlib")


def has_plotly() -> bool:
    return _present("plotly")


def available_backends() -> tuple:
    """Names of the installed plotting back-ends, e.g. ``("matplotlib", "plotly")``."""
    return tuple(n for n, ok in (("matplotlib", has_matplotlib()), ("plotly", has_plotly())) if ok)


def _missing(name: str, feature: str, exc: Exception) -> MissingDependencyError:
    what = f" ({feature})" if feature else ""
    return MissingDependencyError(f"{name} is an optional dependency of sheafomics.viz and is needed here{what}. "
                                  f"Install it with: {_INSTALL[name]}")


def require_matplotlib(feature: str = ""):
    """Import and return ``matplotlib.pyplot`` or raise :class:`MissingDependencyError`."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise _missing("matplotlib", feature, exc) from exc
    return plt


def require_plotly(feature: str = ""):
    """Import and return ``plotly.graph_objects`` or raise :class:`MissingDependencyError`."""
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise _missing("plotly", feature, exc) from exc
    return go


def resolve_backend(backend: str = "auto", supports: tuple = ("plotly", "matplotlib"), feature: str = "") -> str:
    """Pick the drawing back-end.

    ``"auto"`` takes the first installed entry of ``supports`` (listed in order of preference); an explicit name must be
    in ``supports`` and installed. Raises :class:`MissingDependencyError` when nothing usable is installed.
    """
    if backend == "auto":
        for name in supports:
            if name in available_backends():
                return name
        need = " or ".join(supports)
        raise MissingDependencyError(f"no plotting back-end is installed ({need} needed"
                                     f"{' for ' + feature if feature else ''}). "
                                     + "; ".join(_INSTALL[n] for n in supports))
    if backend not in supports:
        raise ValueError(f"backend must be 'auto' or one of {supports}, got {backend!r}")
    if backend not in available_backends():
        raise _missing(backend, feature, ImportError(backend))
    return backend


def _import(name: str):                                                                  # small hook for tests
    return importlib.import_module(name)
