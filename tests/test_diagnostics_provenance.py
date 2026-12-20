import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd

from sheafomics import (Dataset, clique_complex, diagnose, hodge_decompose, load_config, persistent_l1, run_config,
                      simulate_apoptosis, write_example)
from sheafomics import __version__
from sheafomics.cli import main

SRC = str(Path(__file__).resolve().parents[1] / "src")


def random_complex(n=14, p=0.4, seed=0):
    rng = np.random.default_rng(seed)
    W = np.triu((rng.random((n, n)) < p).astype(float), 1)
    return clique_complex(W + W.T)


class TestHodgeSolvers(unittest.TestCase):
    def test_sparse_matches_dense_weighted_and_unweighted(self):
        cx = random_complex()
        rng = np.random.default_rng(1)
        f = rng.normal(size=cx.n_edges)
        w = rng.uniform(0.3, 2.0, cx.n_edges)
        for weights in (None, w):
            a = hodge_decompose(cx, f, weights, solver="dense")
            b = hodge_decompose(cx, f, weights, solver="sparse")
            for k in ("gradient", "curl", "harmonic"):
                np.testing.assert_allclose(a[k], b[k], atol=1e-6, err_msg=k)
            for k in a["fractions"]:
                self.assertAlmostEqual(a["fractions"][k], b["fractions"][k], places=6)

    def test_guards_and_errors(self):
        cx = random_complex()
        f = np.ones(cx.n_edges)
        with self.assertRaises(ValueError) as cm:
            hodge_decompose(cx, f, solver="dense", max_bytes=1000)
        self.assertIn("solver='sparse'", str(cm.exception))
        self.assertEqual(sorted(hodge_decompose(cx, f, solver="auto")["fractions"]), ["curl", "gradient", "harmonic"])
        with self.assertRaises(ValueError):
            hodge_decompose(cx, f, solver="magic")
        W = np.ones((6, 6)) - np.eye(6)
        with self.assertRaises(ValueError):
            persistent_l1(W, 0.5, 0.5, max_edges=5)


class TestDiagnostics(unittest.TestCase):
    @unittest.skipIf(np.lib.NumpyVersion(np.__version__) < "2.0.0",
                     "the simulated draw (one pooled correlation near 0.1) differs between numpy 1.x and 2.x random streams")
    def test_clean_data_has_no_concerns(self):
        st = simulate_apoptosis(m=40, seed=0, effect=0.0)          # null study: same spread in both groups
        d, _ = st.data.standardise()
        self.assertEqual(diagnose(d, st.sheaf()), [])

    def test_recommends_standardise_when_spreads_differ(self):
        st = simulate_apoptosis(m=40, seed=0, effect=0.0)
        X = st.data.X.copy()
        X.loc[st.data.groups == "Disease"] *= 2.5
        d, _ = Dataset(X, st.data.groups).standardise()
        self.assertIn("standardise", " ".join(diagnose(d)))

    def test_flags_small_groups_missing_constant_and_sign_conflicts(self):
        st = simulate_apoptosis(m=40, seed=0)
        X = st.data.X.copy()
        X.iloc[:, 0] = 1.0                                              # constant coordinate
        X.iloc[::2, 3] = np.nan                                         # 50% missing in one layer family
        small = Dataset(X.iloc[list(range(0, 10)) + list(range(40, 80))], st.data.groups.iloc[list(range(0, 10)) + list(range(40, 80))])
        notes = " | ".join(diagnose(small))
        self.assertIn("small groups", notes)
        self.assertIn("constant within a group", notes)
        sh = st.sheaf()
        flipped = Dataset(st.data.X.copy(), st.data.groups)
        cols = [c for c in flipped.X.columns if c[0] == "BAX" and c[1] == "RNA"]
        flipped.X[cols[0]] = -flipped.X[cols[0]]
        self.assertIn("disagrees with the prior sign", " | ".join(diagnose(flipped, sh)))


class TestProvenanceAndCli(unittest.TestCase):
    def test_report_records_input_hashes_and_checks(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            cfg = load_config(write_example(t, m=40, seed=0))
            cfg["compare"] = {"permutations": 20}
            run_config(cfg)
            meta = json.loads((t / "results" / "run.json").read_text())
            self.assertIn("data_checks", meta)
            h = meta["inputs_sha256"]
            self.assertEqual(len(h), 6)                                   # 4 layers + samples + edges
            f = next(k for k in h if k.endswith("edges.csv"))
            self.assertEqual(h[f], hashlib.sha256(Path(f).read_bytes()).hexdigest())
            self.assertIn("## Data checks", (t / "results" / "summary.md").read_text())

    def test_relative_out_is_relative_to_the_current_directory(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / "cfgdir").mkdir(); (t / "cwd").mkdir()
            cfg = write_example(t / "cfgdir", m=30, seed=0)
            c = json.loads(Path(cfg).read_text()); c["compare"]["permutations"] = 20
            Path(cfg).write_text(json.dumps(c))
            old = os.getcwd()
            try:
                os.chdir(t / "cwd")
                with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                    self.assertEqual(main(["run", str(cfg), "--out", "rel_out"]), 0)
                    self.assertEqual(main(["check", str(cfg)]), 0)
            finally:
                os.chdir(old)
            self.assertTrue((t / "cwd" / "rel_out" / "summary.md").exists())
            self.assertFalse((t / "cfgdir" / "rel_out").exists())

    def test_check_prints_data_checks_and_module_entry_point(self):
        with tempfile.TemporaryDirectory() as t:
            cfg = write_example(Path(t), m=30, seed=0)
            out = StringIO()
            with redirect_stdout(out):
                main(["check", cfg])
            self.assertIn("data checks:", out.getvalue())
        r = subprocess.run([sys.executable, "-m", "sheafomics", "--version"], capture_output=True, text=True,
                           env={**os.environ, "PYTHONPATH": SRC})
        self.assertIn(f"sheafomics {__version__}", r.stdout)


if __name__ == "__main__":
    unittest.main()
