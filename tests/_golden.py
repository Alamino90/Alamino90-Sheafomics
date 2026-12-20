"""Reference numbers produced by the core on fixed inputs; tests/test_core_regression.py recomputes them (no result may change).

The inputs (simulated once, stored in golden_inputs.npz) are stored rather than re-simulated, because the stream of
numpy's random generators is not identical across numpy builds; the results then depend only on the core's own arithmetic.

    python tests/_golden.py inputs tests/golden_inputs.npz   # run once (simulators)
    python tests/_golden.py write  tests/golden_reference.json         # only when a numerical change is intended and documented
    python tests/_golden.py manifest tests/core_manifest.json          # SHA-256 of every core module (after an intended edit)
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def _table(df: pd.DataFrame) -> dict:
    out = {}
    for c in df.columns:
        col = df[c]
        if col.dtype == object or str(col.dtype).startswith(("str", "string")):
            out[str(c)] = [str(v) for v in col]
        else:
            out[str(c)] = [None if (isinstance(v, float) and np.isnan(v)) else
                           (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for v in col]
    return out


def _num(x) -> list:
    return [None if np.isnan(v) else float(v) for v in np.asarray(x, float).ravel()]


def _pack(arrays: dict, name: str, X: pd.DataFrame, groups) -> None:
    arrays[f"{name}_X"] = X.to_numpy(float)
    arrays[f"{name}_meta"] = np.array(json.dumps({
        "index": [str(i) for i in X.index],
        "columns": [list(c) if isinstance(c, tuple) else c for c in X.columns],
        "groups": None if groups is None else [str(g) for g in groups]}))


def _unpack(arrays, name: str):
    meta = json.loads(str(arrays[f"{name}_meta"]))
    multi = isinstance(meta["columns"][0], list)
    cols = pd.MultiIndex.from_tuples([tuple(c) for c in meta["columns"]]) if multi else meta["columns"]
    X = pd.DataFrame(arrays[f"{name}_X"], index=meta["index"], columns=cols)
    return X, (None if meta["groups"] is None else pd.Series(meta["groups"], index=meta["index"]))


def make_inputs(path: str) -> None:
    import sheafomics as sn
    a = {}
    s = sn.simulate_apoptosis(m=40, seed=1)
    _pack(a, "apo", s.data.X, s.data.groups)
    r = sn.simulate_rotation_chain(m=80, seed=2, flip=(2, 3))
    _pack(a, "rot", r.data.X, r.data.groups)
    m = sn.simulate_module_study(m=60, seed=1)
    _pack(a, "mod", m.X, None)
    t = sn.simulate_apoptosis_subtypes(m=45, seed=1)
    _pack(a, "sub", t.data.X, t.data.groups)
    rng = np.random.default_rng(0)
    W = np.abs(rng.normal(size=(10, 10)))
    a["hodge_W"] = (W + W.T) / 2
    a["hodge_f"] = rng.normal(size=60)
    np.savez(path, **a)


def compute(inputs_path: str) -> dict:
    import sheafomics as sn
    a = np.load(inputs_path, allow_pickle=False)
    g = {}
    X, grp = _unpack(a, "apo")
    study = sn.simulate_apoptosis(m=40, seed=1)                  # only its structure (sheaf) is used, never its data
    data, _ = sn.Dataset(X, grp).standardise()
    res = sn.compare_groups(study.sheaf(), data, n_perm=40, seed=0)
    g["compare_scalar"] = {"stats": _table(res.stats), "relations": _table(res.relations), "patient": res.patient,
                           "energy": _table(res.patient_energy), "spectra": {k: _num(v) for k, v in res.spectra.items()},
                           "cohomology": res.cohomology}
    X, grp = _unpack(a, "rot")
    rot = sn.simulate_rotation_chain(m=80, seed=2, flip=(2, 3))
    d2, _ = sn.Dataset(X, grp).standardise()
    ms = sn.matrix_maps(rot.stalks, [(u, v) for u, v, _ in rot.edges], method="cca", within=())
    r2 = sn.compare_groups(ms, d2, n_perm=20, seed=0)
    g["compare_maps"] = {"stats": _table(r2.stats), "relations": _table(r2.relations), "patient": r2.patient}
    X, _ = _unpack(a, "mod")
    grp = pd.Series(["A"] * 30 + ["B"] * 30, index=X.index)
    sc = sn.compare_scans(X, grp, n_perm=10, seed=0)
    g["scan"] = {"curves": _table(sc.curves), "stats": _table(sc.stats)}
    w = sn.compare_wgcna(X, grp, n_perm=10, seed=0)
    g["wgcna"] = {"stats": _table(w.stats), "genes": _table(w.genes), "power": float(w.power)}
    X, grp = _unpack(a, "sub")
    sub = sn.simulate_apoptosis_subtypes(m=45, seed=1)
    d3, _ = sn.Dataset(X, grp).standardise()
    mr = sn.compare_multi(sub.sheaf(), d3, n_perm=10, seed=0)
    g["multi"] = {"pairs": _table(mr.pairs), "relations": _table(mr.relations), "omnibus": mr.omnibus}
    cx = sn.clique_complex(a["hodge_W"], 0.7)
    h = sn.hodge_decompose(cx, a["hodge_f"][:cx.n_edges])
    g["hodge"] = {k: _num(h[k]) for k in ("gradient", "curl", "harmonic")} | {"fractions": h["fractions"]}
    return json.loads(json.dumps(g))              # plain JSON types only


def write_manifest(path: str) -> None:
    import hashlib
    from pathlib import Path
    pkg = Path(__file__).resolve().parent.parent / "src" / "sheafomics"
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(pkg.glob("*.py"))}
    note = "SHA-256 of the core modules (src/sheafomics/*.py); tests/test_viz_architecture.py fails when one of them changes."
    with open(path, "w") as f:
        json.dump({"_comment": note, "files": files}, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "manifest":
        write_manifest(sys.argv[2])
        print("written", sys.argv[2])
    elif len(sys.argv) == 3 and sys.argv[1] == "inputs":
        make_inputs(sys.argv[2])
        print("written", sys.argv[2])
    elif len(sys.argv) == 3 and sys.argv[1] == "write":
        with open(sys.argv[2], "w") as f:
            json.dump(compute(str(__import__("pathlib").Path(__file__).with_name("golden_inputs.npz"))), f, indent=0)
        print("written", sys.argv[2])
