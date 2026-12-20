import json
import os
import subprocess
import sys
import tempfile
import importlib.util
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd

from sheafomics import (SUBTYPE_TRUTH, Dataset, Sheaf, adjusted_rand_index, compare_groups, compare_multi, detect_modules,
                      hodge_decompose, module_eigengenes, module_membership, module_trait, simulate_apoptosis,
                      simulate_apoptosis_subtypes, simulate_edge_flow, simulate_module_study)
from sheafomics.baselines import topological_overlap
from sheafomics.cli import main

ROOT = Path(__file__).resolve().parents[1]


class TestMultiGroup(unittest.TestCase):
    def test_detects_subtype_differences_and_controls_the_null(self):
        for seed in range(3):
            st = simulate_apoptosis_subtypes(m=60, seed=seed)
            d, _ = st.data.standardise()
            r = compare_multi(st.sheaf(), d, n_perm=100, seed=seed)
            self.assertLess(r.omnibus["p"], 0.05, seed)
            self.assertEqual(len(r.pairs), 3)
            self.assertTrue(np.all(r.pairs["p_holm"] >= r.pairs["p"] - 1e-12))
        st = simulate_apoptosis_subtypes(m=60, seed=0)
        d, _ = st.data.standardise()
        flagged = set(compare_multi(st.sheaf(), d, n_perm=300, seed=0, pairwise=False).significant()["label"])
        self.assertGreaterEqual(len(flagged & set(sum(SUBTYPE_TRUTH.values(), ()))), 3, flagged)
        rej = 0
        for seed in range(5):
            st = simulate_apoptosis_subtypes(m=60, seed=40 + seed, effect=0.0)
            d, _ = st.data.standardise()
            rej += compare_multi(st.sheaf(), d, n_perm=100, seed=seed, pairwise=False).omnibus["p"] < 0.05
        self.assertLessEqual(rej, 1)

    def test_shapes_summary_and_errors(self):
        st = simulate_apoptosis_subtypes(m=30, seed=1)
        d, _ = st.data.standardise()
        r = compare_multi(st.sheaf(), d, n_perm=30, pairwise=False)
        self.assertTrue(r.pairs["p"].isna().all())
        self.assertEqual([c for c in r.relations.columns if c.startswith("w_") and c != "w_range"],
                         ["w_Normal", "w_SubtypeA", "w_SubtypeB"])
        self.assertIn("omnibus", r.summary())
        with self.assertRaises(ValueError):
            compare_multi(st.sheaf(), type(d)(d.X), n_perm=20)                   # no groups
        with self.assertRaises(ValueError):
            compare_multi(st.sheaf(), d, center="nope")
        two = simulate_apoptosis(m=30, seed=0)
        d2, _ = two.data.standardise()
        self.assertEqual(len(compare_multi(two.sheaf(), d2, n_perm=20).pairs), 1)   # K = 2 works too


class TestModules(unittest.TestCase):
    def setUp(self):
        self.ms = simulate_module_study(seed=0)

    def test_recovery_and_helpers(self):
        for method, floor in (("tom", 0.6), ("spectral", 0.5)):
            lab = detect_modules(self.ms.X, method)
            self.assertGreater(adjusted_rand_index(self.ms.modules, lab), floor, method)
        lab = detect_modules(self.ms.X, "tom", n_modules=3)
        self.assertEqual(sorted(set(lab) - {0}), [1, 2, 3])
        self.assertGreater(adjusted_rand_index(self.ms.modules, lab), 0.6)
        self.assertEqual(int((detect_modules(self.ms.X, "tom", min_size=10 ** 6) == 0).all()), 1)   # all merged to 0
        with self.assertRaises(ValueError):
            detect_modules(self.ms.X, "magic")
        A = np.abs(np.corrcoef(self.ms.X.to_numpy().T)) ** 6
        np.fill_diagonal(A, 0.0)
        T = topological_overlap(A)
        np.testing.assert_allclose(T, T.T)
        self.assertTrue(np.all((T >= -1e-12) & (T <= 1 + 1e-12)))

    def test_eigengenes_and_trait_association(self):
        lab = detect_modules(self.ms.X, "tom")
        eig, var = module_eigengenes(self.ms.X, lab, return_variance=True)
        np.testing.assert_allclose(eig.std(ddof=0).to_numpy(), 1.0, atol=1e-9)
        self.assertTrue((var > 0.2).all() and (var <= 1).all())
        for k in eig.columns:
            genes = lab.index[lab == int(k[2:])]
            self.assertGreater(np.corrcoef(eig[k], self.ms.X[genes].mean(1))[0, 1], 0)      # sign convention
        mt = module_trait(eig, self.ms.traits)
        best = mt.loc[(mt["trait"] == "trait1")].sort_values("p").iloc[0]
        self.assertLess(best["q"], 0.01)
        self.assertGreater(abs(best["r"]), 0.5)
        self.assertTrue((mt.loc[mt["trait"] == "trait2", "q"] > 0.05).all())
        kme = module_membership(self.ms.X, lab, eig)
        self.assertEqual(len(kme), int((lab > 0).sum()))
        self.assertTrue((kme["kME"] > 0.3).mean() > 0.8)
        t = self.ms.traits.copy(); t.iloc[:5, 0] = np.nan; t["const"] = 1.0
        mt2 = module_trait(eig, t, "spearman")
        self.assertTrue(mt2.loc[mt2["trait"] == "const", "r"].isna().all())

    def test_ari_properties(self):
        a = np.array([0, 0, 1, 1, 2, 2])
        self.assertEqual(adjusted_rand_index(a, a), 1.0)
        self.assertEqual(adjusted_rand_index(a, np.array([5, 5, 7, 7, 9, 9])), 1.0)
        rng = np.random.default_rng(0)
        x = rng.integers(0, 4, 400); y = rng.integers(0, 4, 400)
        self.assertLess(abs(adjusted_rand_index(x, y)), 0.05)

    def test_modules_cli(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            ms = self.ms
            ms.X.to_csv(t / "rna.csv", index_label="sample")
            pd.DataFrame({"id": ms.X.index, "group": ms.groups.to_numpy(), "trait1": ms.traits["trait1"].to_numpy(),
                          "trait2": ms.traits["trait2"].to_numpy()}).to_csv(t / "samples.csv", index=False)
            cfg = {"data": {"layers": {"RNA": "rna.csv"}, "samples": "samples.csv", "genes_in": "columns"},
                   "modules": {"method": "tom", "n_modules": 3}, "output": "res"}
            (t / "c.json").write_text(json.dumps(cfg))
            out = StringIO()
            with redirect_stdout(out), redirect_stderr(StringIO()):
                self.assertEqual(main(["modules", str(t / "c.json")]), 0)
            for f in ("modules.csv", "eigengenes.csv", "kME.csv", "module_trait.csv", "modules_summary.md") + \
                    (("module_trait.png",) if importlib.util.find_spec("matplotlib") else ()):
                self.assertTrue((t / "res" / f).exists(), f)
            self.assertIn("trait1", out.getvalue())
            cfg["modules"]["method"] = "nope"
            (t / "bad.json").write_text(json.dumps(cfg))
            with redirect_stderr(StringIO()):
                self.assertEqual(main(["modules", str(t / "bad.json")]), 2)


class TestTwoCells(unittest.TestCase):
    def tri(self, signs):
        sh = Sheaf({"A": ["RNA"], "B": ["RNA"], "C": ["RNA"]})
        for (u, v), s in zip((("A", "B"), ("B", "C"), ("A", "C")), signs):
            sh.add_between(u, v, s, ("RNA",))
        return sh

    def test_balanced_frustrated_and_euler(self):
        c = self.tri([1, -1, -1]).cohomology(two_cells=True)
        self.assertEqual((c["h0"], c["h1"], c["h2"], c["triangles"]), (1, 0, 0, 1))         # the 2-cell fills the loop
        f = self.tri([1, 1, -1]).cohomology(two_cells=True)
        self.assertEqual((f["h0"], f["h1"], f["triangles"], f["frustrated_triangles"]), (0, 0, 0, 1))
        a = simulate_apoptosis(m=10).sheaf().cohomology(two_cells=True)
        self.assertEqual((a["h0"], a["h1"], a["h2"], a["triangles"]), (1, 4, 0, 4))
        for r in (c, f, a):
            self.assertEqual(r["h0"] - r["h1"] + r["h2"], r["euler"])
        w = np.array([1.0, 1.0, 0.0])
        d = self.tri([1, -1, -1]).cohomology(w, two_cells=True)
        self.assertEqual((d["h1"], d["triangles"], d["rows"]), (0, 0, 2))                    # a path, no 2-cell


class TestSimulatorsAndCalibration(unittest.TestCase):
    def test_edge_flow_fractions_recovered_by_both_solvers(self):
        cx, f, truth = simulate_edge_flow(n=14, seed=2)
        for solver in ("dense", "sparse"):
            fr = hodge_decompose(cx, f, solver=solver)["fractions"]
            for k in truth:
                self.assertAlmostEqual(fr[k], truth[k], places=5, msg=(solver, k))
        with self.assertRaises(ValueError):
            simulate_edge_flow(n=4, p=0.0)

    def test_subtypes_and_module_study_shapes(self):
        st = simulate_apoptosis_subtypes(m=20, seed=0)
        self.assertEqual(st.data.X.shape, (60, 17))
        self.assertEqual(sorted(st.data.groups.unique()), ["Normal", "SubtypeA", "SubtypeB"])
        ms = simulate_module_study(m=40, seed=1, n_modules=2, genes_per_module=8, n_background=4)
        self.assertEqual(ms.X.shape, (40, 20))
        self.assertEqual(int((ms.modules > 0).sum()), 16)
        self.assertEqual(simulate_apoptosis(m=20, seed=3).data.X.shape, (40, 17))          # refactor kept the original design

    def test_standardise_option_is_calibrated_when_spreads_differ(self):
        rej_mean = rej_std = 0
        for seed in range(12):
            st = simulate_apoptosis(m=40, seed=300 + seed, effect=0.0)
            X = st.data.X.copy()
            X.loc[st.data.groups == "Disease"] *= 3.0
            d, _ = Dataset(X, st.data.groups).standardise()
            for c in ("standardise",):
                p = compare_groups(st.sheaf(), d, n_perm=100, seed=seed, center=c, relation_tests=False).stats["p"]
                rej_std += int((p < 0.05).sum())
        self.assertLessEqual(rej_std, 4)                       # 36 tests at nominal 5%
        with self.assertRaises(ValueError):
            compare_groups(st.sheaf(), d, n_perm=20, center="rank")


class TestExamples(unittest.TestCase):
    def test_all_example_scripts_run(self):
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "MPLBACKEND": "Agg"}
        scripts = sorted((ROOT / "examples").glob("ex*.py"))
        self.assertGreaterEqual(len(scripts), 5)
        for sc in scripts:
            r = subprocess.run([sys.executable, str(sc)], capture_output=True, text=True, env=env, timeout=180)
            self.assertEqual(r.returncode, 0, f"{sc.name}: {r.stderr[-400:]}")
            self.assertGreater(len(r.stdout), 50, sc.name)


if __name__ == "__main__":
    unittest.main()
