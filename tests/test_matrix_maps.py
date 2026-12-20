import json
import os
import tempfile
import importlib.util
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import scipy.sparse as sp

from sheafomics import (Dataset, MapSheaf, Sheaf, cca, cohomology, compare_groups, global_sections, load_config,
                      matrix_maps, procrustes, regression, run_config, simulate_apoptosis, simulate_rotation_chain,
                      spectrum_summary, spectrum_summary_sparse, validate_config)
from sheafomics.cli import main


def standardised(x):
    return (x - x.mean(0)) / x.std(0)


class TestEstimators(unittest.TestCase):
    def test_scalar_case_reduces_to_the_correlation(self):
        rng = np.random.default_rng(0)
        x = standardised(rng.normal(size=(3000, 1)))
        y = standardised(0.7 * x + 0.5 * rng.normal(size=(3000, 1)))
        r = float((x * y).mean())
        A, B, rho = cca(y, x, ridge=1e-12)
        self.assertAlmostEqual(rho[0], abs(r), places=6)
        self.assertAlmostEqual(A[0, 0] * B[0, 0], 1.0, places=5)          # same-sign weights: row x_u - x_v
        Om, s = procrustes(y, x)
        self.assertAlmostEqual(s, abs(r), places=6)
        self.assertEqual(float(Om[0, 0]), 1.0 if r > 0 else -1.0)
        Bm, R = regression(y, x, ridge=1e-12)
        self.assertAlmostEqual(float(Bm[0, 0]), r, places=6)
        self.assertAlmostEqual(float(R[0]), abs(r), places=6)

    def test_negative_correlation_gives_negative_orientation(self):
        rng = np.random.default_rng(1)
        x = standardised(rng.normal(size=(2000, 1)))
        y = standardised(-0.8 * x + 0.4 * rng.normal(size=(2000, 1)))
        A, B, rho = cca(y, x, ridge=1e-12)
        self.assertLess(float(A[0, 0] * B[0, 0]), 0.0)                    # opposite signs: row x_u + x_v
        self.assertEqual(procrustes(y, x)[0][0, 0], -1.0)                 # row x_u + x_v

    def test_rotation_is_recovered(self):
        rng = np.random.default_rng(2)
        th = np.deg2rad(30)
        Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        Xv = rng.normal(size=(4000, 2))
        Xu = Xv @ Rm.T + 0.05 * rng.normal(size=(4000, 2))
        Om, s = procrustes(Xu, Xv)
        np.testing.assert_allclose(Om.T, Rm, atol=0.02)
        self.assertGreater(s, 0.99)
        B, R = regression(Xu, Xv)
        np.testing.assert_allclose(B, Rm, atol=0.02)
        _, _, rho = cca(Xu, Xv)
        self.assertTrue(np.all(rho > 0.99))
        with self.assertRaises(ValueError):
            procrustes(Xu, Xv[:, :1])
        self.assertEqual(len(cca(Xu, Xv, k=1)[2]), 1)


class TestMapSheaf(unittest.TestCase):
    def study(self, **kw):
        st = simulate_rotation_chain(m=120, seed=kw.pop("seed", 0), **kw)
        d, _ = st.data.standardise()
        return st, d

    def test_structure_and_labels(self):
        st, d = self.study()
        ms = st.map_sheaf("cca")
        self.assertEqual(ms.n_rows, 10)                                   # 5 edges x 2 canonical components
        self.assertEqual(ms.labels[0], "G1-G2 [cca1]")
        self.assertEqual(set(ms.kinds), {"map"})
        self.assertEqual(ms.row_pairs()[0], ("G1", "G2"))
        self.assertEqual(st.map_sheaf("regression").labels[:2], ["G1~G2 [RNA]", "G1~G2 [PROT]"])
        self.assertEqual(st.map_sheaf("procrustes").labels[0], "G1-G2 [rot:RNA]")
        fit = ms.fit_data(d)
        self.assertEqual(fit.delta.shape, (10, 12))
        L = fit.laplacian().toarray()
        self.assertGreaterEqual(np.linalg.eigvalsh(L)[0], -1e-10)
        np.testing.assert_allclose(L, L.T, atol=1e-12)

    def test_matches_the_scalar_sheaf_for_one_dimensional_stalks(self):
        rng = np.random.default_rng(3)
        a = rng.normal(size=2000)
        X = pd.DataFrame({("A", "RNA"): a, ("B", "RNA"): 0.8 * a + 0.5 * rng.normal(size=2000),
                          ("C", "RNA"): 0.6 * a + 0.7 * rng.normal(size=2000)})
        X.columns = pd.MultiIndex.from_tuples(X.columns)
        d, _ = Dataset(X).standardise()
        st = {"A": ["RNA"], "B": ["RNA"], "C": ["RNA"]}
        sc = Sheaf(st)
        for u, v in (("A", "B"), ("B", "C")):
            sc.add_between(u, v, +1, ("RNA",))
        ms = MapSheaf(st)
        for u, v in (("A", "B"), ("B", "C")):
            ms.add_edge(u, v, "cca", ridge=1e-12)
        L1 = sc.fit(d.matrix(sc.coords)).laplacian().toarray()
        L2 = ms.fit_data(d).laplacian().toarray()
        np.testing.assert_allclose(L1, L2, atol=1e-6)

    def test_validation_errors(self):
        ms = MapSheaf({"A": ["RNA", "PROT"], "B": ["RNA"], "C": ["RNA", "PROT"]})
        with self.assertRaises(ValueError):
            ms.add_edge("A", "B", "nope")
        with self.assertRaises(ValueError):
            ms.add_edge("A", "Z")
        with self.assertRaises(ValueError):
            ms.add_edge("A", "A")
        with self.assertRaises(ValueError):
            ms.add_edge("A", "B", "procrustes")                           # 2 layers vs 1
        with self.assertRaises(ValueError):
            ms.add_edge("A", "B", layers_v=["PROT"])                      # B has no PROT
        with self.assertRaises(ValueError):
            MapSheaf({"A": ["RNA", "RNA"]})
        with self.assertRaises(ValueError):
            ms.fit(np.zeros((20, 5)))                                     # no rows yet
        ms.add_edge("A", "C", "cca")
        with self.assertRaises(ValueError) as cm:
            ms.fit(np.random.default_rng(0).normal(size=(8, 5)))          # too few samples
        self.assertIn("complete samples", str(cm.exception))

    def test_missing_values_use_complete_cases(self):
        st, d = self.study()
        M = d.matrix(st.map_sheaf().coords).copy()
        M[::7, 2] = np.nan
        ms = st.map_sheaf("cca")
        fit = ms.fit(M)
        self.assertTrue(np.all(np.isfinite(fit.w)))
        self.assertTrue(np.all(np.isfinite(fit.delta.data)))

    def test_within_relations_and_spearman(self):
        rng = np.random.default_rng(4)
        z = rng.normal(size=300)
        X = pd.DataFrame({("A", "RNA"): z, ("A", "PROT"): 0.9 * z + 0.4 * rng.normal(size=300),
                          ("B", "RNA"): z ** 3 + 0.5 * rng.normal(size=300), ("B", "PROT"): rng.normal(size=300)})
        X.columns = pd.MultiIndex.from_tuples(X.columns)
        d, _ = Dataset(X).standardise()
        ms = MapSheaf(d.stalks)
        self.assertTrue(ms.add_within("A", "RNA", "PROT", +1))
        self.assertFalse(ms.add_within("Z", "RNA", "PROT"))
        ms.add_edge("A", "B", "cca")
        fit = ms.fit_data(d, corr="spearman")
        self.assertEqual(fit.delta.shape[0], 3)
        self.assertEqual(list(ms.kinds), ["within", "map", "map"])
        self.assertEqual(list(ms.signs), [1, 1, 1])
        with self.assertRaises(ValueError):
            ms.fit_data(d, rule="nope")


class TestDirectionChange(unittest.TestCase):
    """What matrix maps add: a flip in the direction of a relation, invisible to same-layer scalar relations."""

    def pval(self, sheaf, d, seed):
        r = compare_groups(sheaf, d, n_perm=100, seed=seed)
        return r.stats.set_index("statistic").loc["Frobenius distance", "p"]

    def test_maps_detect_what_the_scalar_sheaf_misses(self):
        scalar_p, cca_p, proc_p, reg_p = [], [], [], []
        for seed in range(3):
            st = simulate_rotation_chain(m=100, seed=seed)
            d, _ = st.data.standardise()
            scalar_p.append(self.pval(st.scalar_sheaf(), d, seed))
            cca_p.append(self.pval(st.map_sheaf("cca"), d, seed))
            proc_p.append(self.pval(st.map_sheaf("procrustes"), d, seed))
            reg_p.append(self.pval(st.map_sheaf("regression"), d, seed))
        self.assertTrue(all(p <= 0.05 for p in cca_p + proc_p + reg_p), (cca_p, proc_p, reg_p))
        self.assertGreaterEqual(sum(p > 0.05 for p in scalar_p), 2, scalar_p)

    def test_no_flip_no_detection(self):
        rej = 0
        for seed in range(5):
            st = simulate_rotation_chain(m=100, seed=50 + seed, flipped=False)
            d, _ = st.data.standardise()
            rej += self.pval(st.map_sheaf("cca"), d, seed) <= 0.05
        self.assertLessEqual(rej, 1)

    def test_rotation_study_properties(self):
        a = simulate_rotation_chain(m=30, seed=1)
        b = simulate_rotation_chain(m=30, seed=1)
        self.assertTrue(a.data.X.equals(b.data.X))
        self.assertEqual(a.data.X.shape, (60, 12))
        self.assertEqual(a.truth, ("G3-G4", "G4-G5"))
        self.assertEqual(simulate_rotation_chain(m=30, flipped=False).truth, ())
        with self.assertRaises(ValueError):
            simulate_rotation_chain(m=3)


class TestCohomology(unittest.TestCase):
    def triangle(self, signs):
        sh = Sheaf({"A": ["RNA"], "B": ["RNA"], "C": ["RNA"]})
        for (u, v), sg in zip((("A", "B"), ("B", "C"), ("A", "C")), signs):
            sh.add_between(u, v, sg, ("RNA",))
        return sh

    def test_balanced_and_frustrated_triangles(self):
        bal = self.triangle([1, -1, -1]).cohomology()
        self.assertEqual((bal["h0"], bal["h1"], bal["euler"]), (1, 1, 0))
        fru = self.triangle([1, 1, -1]).cohomology()
        self.assertEqual((fru["h0"], fru["h1"]), (0, 0))
        for c in (bal, fru):
            self.assertEqual(c["h0"] - c["h1"], c["coords"] - c["rows"])         # Euler characteristic

    def test_apoptosis_example_matches_the_counts_in_the_paper(self):
        st = simulate_apoptosis(m=10)
        c = st.sheaf().cohomology()
        self.assertEqual((c["coords"], c["rows"], c["h0"], c["h1"]), (17, 24, 1, 8))

    def test_zero_weight_rows_are_dropped_and_sparse_agrees(self):
        sh = self.triangle([1, -1, -1])
        c = cohomology(sh.delta, np.array([1.0, 1.0, 0.0]))
        self.assertEqual((c["h0"], c["h1"], c["rows"]), (1, 0, 2))             # a path: no loop left
        rng = np.random.default_rng(0)
        D = sp.random(200, 150, density=0.02, random_state=1, format="csr")
        D.data[:] = rng.choice([-1.0, 1.0], len(D.data))
        self.assertEqual(cohomology(D, sparse=False)["h0"], cohomology(D, sparse=True)["h0"])

    def test_global_sections_have_zero_energy(self):
        sh = self.triangle([1, -1, -1])
        basis = global_sections(sh.delta)
        self.assertEqual(basis.shape, (3, 1))
        np.testing.assert_allclose(sh.delta @ basis, 0.0, atol=1e-12)
        self.assertEqual(global_sections(self.triangle([1, 1, -1]).delta).shape[1], 0)


class TestSparseSheaf(unittest.TestCase):
    def big_sheaf(self, n=400, seed=0):
        rng = np.random.default_rng(seed)
        sh = Sheaf({f"g{i}": ["RNA"] for i in range(n)})
        edges = set()
        for i in range(n - 1):
            edges.add((i, i + 1))
        while len(edges) < 3 * n:
            a, b = sorted(rng.choice(n, 2, replace=False))
            edges.add((int(a), int(b)))
        for a, b in sorted(edges):
            sh.add_between(f"g{a}", f"g{b}", int(rng.choice([-1, 1])), ("RNA",))
        return sh, rng.uniform(0.2, 1.0, len(edges))

    def test_sparse_matches_dense(self):
        sh, w = self.big_sheaf()
        _, d = sh.stats(w, sparse=False)
        lam, s = sh.stats(w, sparse=True)
        self.assertEqual(len(lam), 0)
        for k in ("gap", "lambda_max", "eigen_ratio", "gap_sym", "max_sym", "trace"):
            self.assertAlmostEqual(d[k], s[k], delta=1e-6 * max(1.0, abs(d[k])), msg=k)
        self.assertEqual(d["dim_kernel"], s["dim_kernel"])
        self.assertTrue(np.isnan(s["kirchhoff"]))

    def test_kernel_dimension_counts_components(self):
        blocks = [sp.coo_matrix(np.array([[1.0, -1], [-1, 1]])) for _ in range(3)]
        blocks.append(sp.coo_matrix(np.array([[2.0, -1, -1], [-1, 2, -1], [-1, -1, 2]])))
        L = sp.block_diag(blocks)
        s = spectrum_summary_sparse(sp.csr_matrix(L))
        self.assertEqual(s["dim_kernel"], 4)
        self.assertFalse(s["kernel_is_lower_bound"])
        self.assertAlmostEqual(s["gap"], 2.0, places=6)
        self.assertEqual(s["dim_kernel"], spectrum_summary(L)[1]["dim_kernel"])

    def test_compare_groups_sparse_gives_the_same_gap_and_frobenius(self):
        st = simulate_apoptosis(m=60, seed=2)
        d, _ = st.data.standardise()
        a = compare_groups(st.sheaf(), d, n_perm=40, seed=1, sparse=False)
        b = compare_groups(st.sheaf(), d, n_perm=40, seed=1, sparse=True)
        np.testing.assert_allclose(a.stats.iloc[:, 1:5].to_numpy(float), b.stats.iloc[:, 1:5].to_numpy(float),
                                   rtol=1e-6, atol=1e-8)
        self.assertEqual(b.spectra, {})
        self.assertTrue(b.params["sparse"])
        self.assertEqual(a.cohomology, b.cohomology)


class TestConfigMapsAndCli(unittest.TestCase):
    def write(self, tmp, method="cca", **tpl):
        st = simulate_rotation_chain(m=60, seed=0)
        X = st.data.X
        for layer in ("RNA", "PROT"):
            sub = X.xs(layer, axis=1, level=1)
            sub.index.name = "sample"
            sub.to_csv(tmp / f"{layer.lower()}.csv")
        pd.DataFrame(st.edges, columns=["source", "target", "sign"]).to_csv(tmp / "edges.csv", index=False)
        pd.DataFrame({"id": X.index, "group": st.data.groups.to_numpy()}).to_csv(tmp / "samples.csv", index=False)
        cfg = {"data": {"layers": {"RNA": "rna.csv", "PROT": "prot.csv"}, "samples": "samples.csv", "genes_in": "auto"},
               "edges": "edges.csv", "template": "matrix_maps",
               "template_options": {"method": method, "within": [], **tpl},
               "compare": {"reference": "Normal", "permutations": 30, "seed": 0}, "output": "results"}
        (tmp / "config.json").write_text(json.dumps(cfg))
        return tmp / "config.json"

    def test_matrix_maps_template_through_the_config(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            out = run_config(load_config(self.write(t, "procrustes")))
            self.assertIsInstance(out.sheaf, MapSheaf)
            self.assertEqual(out.sheaf.n_rows, 10)
            md = (t / "results" / "summary.md").read_text()
            self.assertIn("Cohomology of the pooled sheaf", md)
            self.assertTrue(out.result.params["maps_estimated"])
            for f in ("relations.csv",) + (("figure.png",) if importlib.util.find_spec("matplotlib") else ()):
                self.assertTrue((t / "results" / f).exists())
            out2 = run_config(load_config(self.write(t, "cca", layers=["RNA", "PROT"], n_components=1)))
            self.assertEqual(out2.sheaf.n_rows, 5)

    def test_cli_and_validation(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            cfg = self.write(t, "regression")
            out, err = StringIO(), StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(main(["check", str(cfg)]), 0)
                self.assertEqual(main(["run", str(cfg)]), 0)
            self.assertIn("10 relations", out.getvalue())
            self.assertIn("global sections (dim H0)", out.getvalue())
            bad = load_config(self.write(t, "nope"))
            with self.assertRaises(ValueError) as cm:
                validate_config(bad)
            self.assertIn("method", str(cm.exception))
            no_edges = load_config(cfg)
            no_edges["edges"] = None
            with self.assertRaises(ValueError):
                validate_config(no_edges)

    def test_matrix_maps_function_checks_layers(self):
        with self.assertRaises(ValueError):
            matrix_maps({"A": ["RNA"], "B": ["PROT"]}, [("A", "B", 1)], layers=["RNA"])


if __name__ == "__main__":
    unittest.main()
