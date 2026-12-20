"""File readers: layer tables, edge tables, sample/group tables.

Layer files are CSV/TSV tables with sample ids in the first column. Genes may be in columns
(default) or in rows; ``genes_in="auto"`` decides by overlap with a list of known node ids.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd


def read_table(path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"file not found: {path}")
    sep = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    return pd.read_csv(path, sep=sep, index_col=0, low_memory=False)


def orient(df: pd.DataFrame, genes_in: str = "columns", known=None) -> pd.DataFrame:
    """Return a samples x genes table."""
    if genes_in == "columns":
        out = df
    elif genes_in == "rows":
        out = df.T
    elif genes_in == "auto":
        if not known:
            raise ValueError("genes_in='auto' needs known node ids (for example from the edge table)")
        known = {str(k) for k in known}
        c = sum(str(x) in known for x in df.columns)
        r = sum(str(x) in known for x in df.index)
        out = df if c >= r else df.T
    else:
        raise ValueError("genes_in must be 'columns', 'rows' or 'auto'")
    out = out.apply(pd.to_numeric, errors="coerce")
    out.index = [str(i) for i in out.index]
    out.columns = [str(c) for c in out.columns]
    return out.dropna(how="all").dropna(how="all", axis=1)


def load_layers(paths: dict, genes_in: str = "columns", known=None, base=None) -> dict:
    """``{layer: path}`` -> ``{layer: samples x genes DataFrame}``."""
    base = Path(base) if base else Path(".")
    out = {}
    for layer, p in paths.items():
        pp = Path(p)
        out[str(layer)] = orient(read_table(pp if pp.is_absolute() else base / pp), genes_in, known)
    return out


def load_edges(path, require_sign: bool = False) -> pd.DataFrame:
    """Edge table with columns ``source``, ``target`` and optionally ``sign`` (+1/-1), ``weight``."""
    path = Path(path)
    sep = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    df = pd.read_csv(path, sep=sep)
    for col in ("source", "target"):
        if col not in df.columns:
            raise ValueError(f"edge table {path.name} needs a '{col}' column (found {list(df.columns)})")
    df["source"], df["target"] = df["source"].astype(str), df["target"].astype(str)
    if "sign" in df.columns:
        if not set(df["sign"].unique()) <= {-1, 1}:
            raise ValueError("edge 'sign' values must be +1 or -1")
        df["sign"] = df["sign"].astype(int)
    elif require_sign:
        raise ValueError(f"edge table {path.name} needs a 'sign' column (+1 / -1)")
    if (df["source"] == df["target"]).any():
        raise ValueError("self-loops in the edge table")
    pairs = df.apply(lambda r: tuple(sorted((r["source"], r["target"]))), axis=1)
    if pairs.duplicated().any():
        raise ValueError(f"duplicate edges: {sorted(set(pairs[pairs.duplicated()]))[:3]}")
    return df


def load_groups(path, id_col: str = "id", group_col: str = "group") -> pd.Series:
    path = Path(path)
    sep = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    df = pd.read_csv(path, sep=sep)
    for col in (id_col, group_col):
        if col not in df.columns:
            raise ValueError(f"sample table {path.name} needs a '{col}' column (found {list(df.columns)})")
    s = df.set_index(df[id_col].astype(str))[group_col].astype(str)
    if s.index.duplicated().any():
        raise ValueError("duplicate sample ids in the sample table")
    return s


def file_hashes(paths) -> dict:
    """SHA-256 of each input file (recorded in ``run.json`` so a report can be tied to its exact inputs)."""
    return {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}
