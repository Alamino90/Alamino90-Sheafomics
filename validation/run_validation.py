"""Reproduce the validation rows of the README (null designs with mean shifts and variance changes, WGCNA-style baseline).

    python validation/run_validation.py                 # everything (about 10 minutes on two cores)
    python validation/run_validation.py --parts A,B     # a subset
    python validation/run_validation.py --seeds-sheaf 20 --seeds-scan 10 --parts A,B,C,D   # quick smoke run

Parts
  A  sheaf comparison, 7-gene null study (effect = 0), group 2 shifted by a constant in sd units on every coordinate
  B  density scan, 60 genes with two correlated blocks, identical in both groups, group 2 shifted gene by gene
  C  density scan vs WGCNA-style baseline on the same data: null, mean shift, moderate and strong structural change
  D  sheaf comparison when group 2's coordinates are rescaled (same correlations, different variances)
  E  the planted-effect rows of the README table (power, false positives, relation tests), with and without centering

Every cell is a rejection rate at p < 0.05 over the stated number of seeds. For a true null the nominal rate is 0.05
(binomial sd about 0.02 at 100 seeds, 0.035 at 40). ``center=False`` permutes without centering.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from sheafomics import Dataset, compare_groups, compare_scans, compare_wgcna, simulate_apoptosis

GROUP_M_SHEAF, PERM = 60, 100
G, M_SCAN = 60, 100
DENS = (0.02, 0.05, 0.1, 0.2, 0.3)


# ---------------------------------------------------------------- part A / D: sheaf
def _sheaf_one(args):
    seed, kind, amount, center = args
    study = simulate_apoptosis(m=GROUP_M_SHEAF, seed=seed, effect=0.0)
    X = study.data.X.copy()
    dis = (study.data.groups == "Disease").to_numpy()
    rng = np.random.default_rng(10_000 + seed)
    sd = X.std(ddof=0).to_numpy()
    if kind == "mean":
        X.loc[dis, :] = X.loc[dis, :].to_numpy() + amount * sd
    elif kind == "scale":
        X.loc[dis, :] = X.loc[dis, :].to_numpy() * np.exp(amount * rng.normal(size=X.shape[1]))
    data, _ = Dataset(X, study.data.groups).standardise()
    res = compare_groups(study.sheaf(), data, n_perm=PERM, seed=seed, center=center)
    p = res.stats["p"].to_numpy()
    return {"trace": p[0] < 0.05, "gap": p[1] < 0.05, "Frobenius": p[2] < 0.05,
            "relations": int((res.relations["q_w"] < 0.05).sum())}


# ---------------------------------------------------------------- part B / C: scan and WGCNA
def _gen(m, rng, load):
    z = rng.normal(size=(m, 2))
    X = rng.normal(size=(m, G))
    X[:, : G // 2] += load * z[:, [0]]
    X[:, G // 2:] += load * z[:, [1]]
    return X


def _scan_data(seed, design):
    rng = np.random.default_rng(seed)
    load_b = {"null": 1.0, "mean": 1.0, "moderate": 0.6, "strong": 0.0}[design[0]]
    A, B = _gen(M_SCAN, rng, 1.0), _gen(M_SCAN, rng, load_b)
    if design[0] == "mean":
        B = B + design[1] * B.std(0) * np.sign(rng.normal(size=G))
    X = pd.DataFrame(np.vstack([A, B]), columns=[f"g{i}" for i in range(G)])
    return X, ["Normal"] * M_SCAN + ["Disease"] * M_SCAN


def _scan_one(args):
    seed, design, center = args
    X, groups = _scan_data(seed, design)
    sc = compare_scans(X, groups, densities=DENS, metrics=("gap", "trace", "components"), method="pearson",
                       n_perm=PERM, seed=seed, center=center).stats.set_index("metric")["p"]
    return {"trace": sc["trace"] < 0.05, "gap": sc["gap"] < 0.05, "components": sc["components"] < 0.05}


def _wgcna_one(args):
    seed, design, center = args
    X, groups = _scan_data(seed, design)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = compare_wgcna(X, groups, power=6, method="pearson", n_perm=PERM, seed=seed,
                           center=center).stats.set_index("statistic")["p"]
    return {"mean connectivity": st["mean connectivity"] < 0.05, "adjacency distance": st["adjacency distance"] < 0.05,
            "TOM distance": st["TOM distance"] < 0.05}


# ---------------------------------------------------------------- part E: planted effects
def _planted_one(args):
    seed, m, effect, center = args
    study = simulate_apoptosis(m=m, seed=seed, effect=effect)
    data, _ = study.data.standardise()
    res = compare_groups(study.sheaf(), data, n_perm=200, seed=seed, center=center)
    p = res.stats["p"].to_numpy()
    rel = res.relations
    flagged = set(rel.loc[rel["q_w"] < 0.05, "label"])
    out = {"trace": p[0] < 0.05, "gap": p[1] < 0.05, "Frobenius": p[2] < 0.05,
           "unaltered": len(flagged - set(study.truth)), "any": len(flagged) > 0}
    out.update({f"flag {t}": t in flagged for t in study.truth})
    return out


def _rates(rows):
    df = pd.DataFrame(rows)
    return df.mean().round(2).to_dict()


def _run(pool, fn, seeds, cfgs):
    out = []
    for cfg in cfgs:
        rows = list(pool.map(fn, [(s,) + tuple(cfg) for s in range(seeds)], chunksize=2))
        out.append((cfg, rows))
    return out


def _fmt(d):
    return " / ".join(f"{v:.2f}" for v in d.values())


def _centering(center):
    return "centred (default)" if center else "no centering (center=False)"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", default="A,B,C,D,E")
    ap.add_argument("--seeds-sheaf", type=int, default=100)
    ap.add_argument("--seeds-scan", type=int, default=40)
    ap.add_argument("--seeds-planted", type=int, default=30)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=None, help="also write the tables to this markdown file")
    a = ap.parse_args(argv)
    parts = {p.strip().upper() for p in a.parts.split(",")}
    lines = [f"SheafOmics validation; sheaf: {GROUP_M_SHEAF} samples per group, {PERM} permutations, {a.seeds_sheaf} seeds; "
             f"scan/WGCNA: {G} genes, {M_SCAN} samples per group, {PERM} permutations, {a.seeds_scan} seeds; "
             "cells are rejection rates at p < 0.05", ""]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        if "A" in parts:
            lines += ["A. sheaf comparison, null study, group 2 shifted by s sd on every coordinate",
                      "| shift | centering | trace | gap | Frobenius | relations q<0.05 per run |", "|---|---|---|---|---|---|"]
            for center in (False, True):
                for s in (0.0, 1.0, 2.0):
                    rows = list(pool.map(_sheaf_one, [(k, "mean", s, center) for k in range(a.seeds_sheaf)], chunksize=2))
                    r = _rates([{k: v for k, v in x.items() if k != "relations"} for x in rows])
                    rel = np.mean([x["relations"] for x in rows])
                    lines.append(f"| {s:.0f} sd | {_centering(center)} | {r['trace']:.2f} | "
                                 f"{r['gap']:.2f} | {r['Frobenius']:.2f} | {rel:.2f} |")
                    print(lines[-1], flush=True)
            lines.append("")
        if "D" in parts:
            lines += ["D. sheaf comparison, null study, group 2 coordinates rescaled by exp(s z), z ~ N(0,1) per coordinate",
                      "| s | centering | trace | gap | Frobenius | relations q<0.05 per run |", "|---|---|---|---|---|---|"]
            for center in (False, True):
                for s in (0.5, 1.0):
                    rows = list(pool.map(_sheaf_one, [(k, "scale", s, center) for k in range(a.seeds_sheaf)], chunksize=2))
                    r = _rates([{k: v for k, v in x.items() if k != "relations"} for x in rows])
                    rel = np.mean([x["relations"] for x in rows])
                    lines.append(f"| {s} | {_centering(center)} | {r['trace']:.2f} | "
                                 f"{r['gap']:.2f} | {r['Frobenius']:.2f} | {rel:.2f} |")
                    print(lines[-1], flush=True)
            lines.append("")
        if "B" in parts:
            lines += ["B. density scan (Pearson, |r| weights), null structure, group 2 shifted gene by gene by s sd",
                      "| shift | centering | trace area | gap area | components area |", "|---|---|---|---|---|"]
            for center in (False, True):
                for s in (0.0, 1.0, 2.0):
                    rows = list(pool.map(_scan_one, [(k, ("mean", s), center) for k in range(a.seeds_scan)], chunksize=2))
                    r = _rates(rows)
                    lines.append(f"| {s:.0f} sd | {_centering(center)} | {r['trace']:.2f} | "
                                 f"{r['gap']:.2f} | {r['components']:.2f} |")
                    print(lines[-1], flush=True)
            lines.append("")
        if "C" in parts:
            lines += ["C. density scan vs WGCNA-style baseline (power 6, unsigned, Pearson), same data, centering on",
                      "| design | scan: trace / gap / components | "
                      "WGCNA-style: mean connectivity / adjacency distance / TOM distance |",
                      "|---|---|---|"]
            designs = [("no difference", ("null", 0.0)), ("mean shift 2 sd", ("mean", 2.0)),
                       ("moderate structural change (block loading 1.0 -> 0.6)", ("moderate", 0.0)),
                       ("strong structural change (block loading 1.0 -> 0)", ("strong", 0.0))]
            for name, d in designs:
                rs = list(pool.map(_scan_one, [(k, d, True) for k in range(a.seeds_scan)], chunksize=2))
                rw = list(pool.map(_wgcna_one, [(k, d, True) for k in range(a.seeds_scan)], chunksize=2))
                lines.append(f"| {name} | {_fmt(_rates(rs))} | {_fmt(_rates(rw))} |")
                print(lines[-1], flush=True)
            lines.append("")
            lines += ["C2. WGCNA-style baseline, mean shift 2 sd, with and without centering",
                      "| centering | mean connectivity / adjacency distance / TOM distance |", "|---|---|"]
            for center in (False, True):
                rw = list(pool.map(_wgcna_one, [(k, ("mean", 2.0), center) for k in range(a.seeds_scan)], chunksize=2))
                lines.append(f"| {'on' if center else 'off'} | {_fmt(_rates(rw))} |")
                print(lines[-1], flush=True)
            lines.append("")
        if "E" in parts:
            lines += [f"E. planted-effect study ({a.seeds_planted} seeds; global statistics: m=200 per group, "
                      "relation tests: m=150, 200 permutations)",
                      "| check | no centering (center=False) | centering (center=True, default) |", "|---|---|---|"]
            res = {}
            for center in (False, True):
                for m, eff in ((200, 1.0), (200, 0.5), (200, 0.0), (150, 1.0), (150, 0.0)):
                    res[(center, m, eff)] = list(pool.map(
                        _planted_one, [(k, m, eff, center) for k in range(a.seeds_planted)], chunksize=2))

            def col(center, m, eff, key):
                return float(np.mean([r[key] for r in res[(center, m, eff)]]))

            for stat in ("Frobenius", "trace", "gap"):
                cells = [" / ".join(f"{col(c, 200, e, stat):.2f}" for e in (1.0, 0.5, 0.0)) for c in (False, True)]
                lines.append(f"| {stat}: rejection at full / half / no effect (m=200) | {cells[0]} | {cells[1]} |")
            truth = [k for k in res[(True, 150, 1.0)][0] if k.startswith("flag ")]
            for t in truth:
                lines.append(f"| relation test: planted {t[5:]} flagged (m=150, q<0.05) | "
                             f"{col(False, 150, 1.0, t):.2f} | {col(True, 150, 1.0, t):.2f} |")
            lines.append(f"| relation test: unaltered relations flagged, mean of 19 (m=150) | "
                         f"{col(False, 150, 1.0, 'unaltered'):.1f} | {col(True, 150, 1.0, 'unaltered'):.1f} |")
            lines.append(f"| relation test: seeds with any discovery when there is no effect (m=150) | "
                         f"{col(False, 150, 0.0, 'any'):.2f} | {col(True, 150, 0.0, 'any'):.2f} |")
            for ln in lines[-(len(truth) + 5):]:
                print(ln, flush=True)
            lines.append("")
    lines.append(f"({time.time() - t0:.0f} s)")
    text = "\n".join(lines)
    print("\n" + text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
