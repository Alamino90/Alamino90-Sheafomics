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

from sheafomics import (Dataset, Network, betti, clique_complex, compare_scans, hodge_decompose,
                      hodge_laplacians, persistent_l1, spectral_scan, threshold_density, write_example)
from sheafomics.cli import main


def square(diag=False, w=1.0):
    W = np.zeros((4, 4))
    for i, j in [(0, 1), (1, 2), (2, 3), (0, 3)] + ([(0, 2)] if diag else []):
        W[i, j] = W[j, i] = w
    return W


class TestTopology(unittest.TestCase):
    def test_square_and_filled_square_match_the_paper(self):
        cx = clique_complex(square())
        self.assertEqual(betti(cx), (1, 1, 0))
        L = hodge_laplacians(cx)
        np.testing.assert_allclose(np.linalg.eigvalsh(L["L0"].toarray()), [0, 2, 2, 4], atol=1e-12)
        np.testing.assert_allclose(np.linalg.eigvalsh(L["L1"].toarray()), [0, 2, 2, 4], atol=1e-12)
        cx = clique_complex(square(True))
        self.assertEqual((cx.n_edges, cx.n_tris), (5, 2))
        self.assertEqual(betti(cx), (1, 0, 0))
        L = hodge_laplacians(cx)
        np.testing.assert_allclose(np.linalg.eigvalsh(L["L0"].toarray()), [0, 2, 4, 4], atol=1e-12)
        np.testing.assert_allclose(np.linalg.eigvalsh(L["L1"].toarray()), [2, 2, 4, 4, 4], atol=1e-12)
        self.assertEqual(cx.n_tris - cx.n_edges + cx.n, 2 - 5 + 4)

    def test_coboundary_squares_to_zero_and_euler(self):
        rng = np.random.default_rng(0)
        A = (rng.random((15, 15)) < 0.35).astype(float)
        W = np.triu(A, 1); W = W + W.T
        cx = clique_complex(W)
        self.assertGreater(cx.n_tris, 0)
        self.assertEqual(abs(cx.d1 @ cx.d0).max(), 0.0)
        b0, b1, b2 = betti(cx)
        self.assertEqual(cx.n - cx.n_edges + cx.n_tris, b0 - b1 + b2)
        nullity = int((np.linalg.eigvalsh(hodge_laplacians(cx)["L1"].toarray()) < 1e-9).sum())
        self.assertEqual(nullity, b1)                           # Hodge theorem

    def test_hodge_decomposition(self):
        cx = clique_complex(square())
        ring = np.array([1.0, -1.0, 1.0, 1.0])                  # edges (0,1),(0,3),(1,2),(2,3): circulation
        fr = hodge_decompose(cx, ring)["fractions"]
        self.assertAlmostEqual(fr["harmonic"], 1.0)
        u = np.array([0.0, 1.0, 3.0, 2.0])
        grad_flow = cx.d0 @ u
        fr = hodge_decompose(cx, grad_flow)["fractions"]
        self.assertAlmostEqual(fr["gradient"], 1.0)
        cxf = clique_complex(square(True))
        ring2 = np.zeros(5)
        idx = {e: k for k, e in enumerate(cxf.edges)}
        ring2[idx[(0, 1)]] = ring2[idx[(1, 2)]] = ring2[idx[(2, 3)]] = 1.0
        ring2[idx[(0, 3)]] = -1.0
        fr = hodge_decompose(cxf, ring2)["fractions"]
        self.assertAlmostEqual(fr["curl"], 1.0)                 # the diagonal fills the loop
        self.assertAlmostEqual(fr["harmonic"], 0.0, places=9)

    def test_parts_are_orthogonal_weighted_and_unweighted(self):
        rng = np.random.default_rng(1)
        A = (rng.random((12, 12)) < 0.4).astype(float)
        W = np.triu(A, 1); W = W + W.T
        cx = clique_complex(W)
        f = rng.normal(size=cx.n_edges)
        w = rng.uniform(0.3, 2.0, cx.n_edges)
        for weights in (None, w):
            h = hodge_decompose(cx, f, weights)
            q = np.ones(cx.n_edges) if weights is None else weights
            g, c, hm = h["gradient"], h["curl"], h["harmonic"]
            np.testing.assert_allclose(g + c + hm, f, atol=1e-8)
            for a, b in ((g, c), (g, hm), (c, hm)):
                self.assertAlmostEqual(float(a @ (q * b)), 0.0, places=8)
            self.assertAlmostEqual(sum(h["fractions"].values()), 1.0, places=9)
        with self.assertRaises(ValueError):
            hodge_decompose(cx, f[:-1])

    def test_persistent_loops(self):
        W = square(w=0.8); W[0, 2] = W[2, 0] = 0.5
        self.assertEqual(persistent_l1(W, 0.6, 0.6)["beta1"], 1)    # the loop at tau 0.6
        self.assertEqual(persistent_l1(W, 0.6, 0.4)["beta1"], 0)    # filled once the diagonal appears
        W5 = np.zeros((5, 5)); W5[:4, :4] = square(w=0.8); W5[3, 4] = W5[4, 3] = 0.3
        self.assertEqual(persistent_l1(W5, 0.6, 0.2)["beta1"], 1)   # a pendant edge does not fill it
        # no new edges: equals L1 at that threshold
        cx = clique_complex(square(True)); lam = persistent_l1(square(True), 0.5, 0.5)["eigenvalues"]
        np.testing.assert_allclose(np.sort(lam), np.linalg.eigvalsh(hodge_laplacians(cx)["L1"].toarray()), atol=1e-9)
        with self.assertRaises(ValueError):
            persistent_l1(W, 0.2, 0.6)


class TestThresholdDensityTies(unittest.TestCase):
    """Ties at the threshold must never add edges beyond the requested number (equal densities for every group)."""

    N = 10
    IU = np.triu_indices(10, 1)                       # 45 pairs, row by row

    def matrix(self, vals):
        W = np.zeros((self.N, self.N)); W[self.IU] = vals
        return W + W.T

    def kept(self, Wp):
        return set(np.flatnonzero(Wp[self.IU] > 0).tolist())

    @staticmethod
    def expected_edges(p, n_pairs=45):
        return max(1, int(round(p * n_pairs)))

    def test_all_weights_equal_keeps_exactly_the_requested_number(self):
        W = self.matrix(np.ones(45))
        for p in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
            Wp, tau = threshold_density(W, p)
            self.assertEqual(len(self.kept(Wp)), self.expected_edges(p), p)
            self.assertEqual(tau, 1.0)

    def test_the_reported_case_ten_genes_ten_percent(self):
        Wp, _ = threshold_density(self.matrix(np.ones(45)), 0.10)
        self.assertEqual(len(self.kept(Wp)), 4)                      # not all 45

    def test_ties_at_the_threshold_are_cut_in_pair_order(self):
        vals = np.full(45, 0.1)
        vals[[40, 41]] = (0.9, 0.8)                                  # two clearly stronger pairs
        vals[[3, 7, 12, 20, 25, 30, 33]] = 0.5                       # seven pairs tie at the threshold
        Wp, tau = threshold_density(self.matrix(vals), 5 / 45)       # k = 5: both strong pairs + 3 of the 7 tied
        self.assertEqual(self.kept(Wp), {40, 41, 3, 7, 12})          # the first three tied pairs in pair order
        self.assertEqual(tau, 0.5)

    def test_ties_among_the_strongest_pairs(self):
        vals = np.linspace(0.01, 0.4, 45)
        vals[[5, 9, 11]] = 0.9                                       # three tied pairs above everything else
        Wp, tau = threshold_density(self.matrix(vals), 5 / 45)
        kept = self.kept(Wp)
        self.assertEqual(len(kept), 5)
        self.assertTrue({5, 9, 11} <= kept)
        self.assertEqual(tau, float(np.sort(vals)[-5]))

    def test_many_exact_zeros_do_not_break_it(self):
        vals = np.zeros(45); vals[[2, 8, 15, 30, 44]] = (0.7, 0.6, 0.5, 0.4, 0.3)
        Wp, tau = threshold_density(self.matrix(vals), 0.5)          # k = 22 > 5 nonzero pairs: the threshold is 0
        self.assertEqual(self.kept(Wp), {2, 8, 15, 30, 44})
        self.assertEqual(tau, 0.0)

    def test_smallest_density_keeps_one_pair(self):
        Wp, _ = threshold_density(self.matrix(np.ones(45)), 0.001)
        self.assertEqual(self.kept(Wp), {0})                         # k = 1, first pair in pair order

    def test_output_is_symmetric_deterministic_and_leaves_the_input_alone(self):
        rng = np.random.default_rng(5)
        W = self.matrix(rng.choice([0.2, 0.5, 0.9], size=45)); W0 = W.copy()
        a, ta = threshold_density(W, 0.2); b, tb = threshold_density(W, 0.2)
        np.testing.assert_array_equal(a, b); self.assertEqual(ta, tb)
        np.testing.assert_array_equal(a, a.T); self.assertTrue((np.diag(a) == 0).all())
        np.testing.assert_array_equal(W, W0)
        self.assertTrue(set(np.unique(a)) <= {0.0, 0.2, 0.5, 0.9})   # kept weights are the original weights

    def test_without_ties_the_result_is_unchanged(self):
        """Continuous weights have no ties: the result is identical to the plain 'k strongest' rule."""
        rng = np.random.default_rng(11)
        for n in (8, 20):
            A = rng.random((n, n)); W = np.triu(A, 1); W = W + W.T
            iu = np.triu_indices(n, 1)
            for p in (0.03, 0.1, 0.25, 0.5, 1.0):
                vals = W[iu]; k = max(1, int(round(p * len(vals))))
                tau_ref = np.sort(vals)[-k]; keep = vals >= tau_ref
                ref = np.zeros_like(W); ref[iu[0][keep], iu[1][keep]] = vals[keep]; ref = ref + ref.T
                Wp, tau = threshold_density(W, p)
                np.testing.assert_array_equal(Wp, ref)
                self.assertEqual(tau, float(tau_ref))

    def test_scan_has_equal_edge_counts_at_every_density_when_weights_tie(self):
        rng = np.random.default_rng(3)
        W = self.matrix(rng.choice([0.3, 0.6, 0.9], size=45))
        densities = (0.05, 0.1, 0.2, 0.3)
        sc = spectral_scan(W, densities)
        self.assertEqual(sc["edges"].tolist(), [self.expected_edges(p) for p in densities])


class TestScan(unittest.TestCase):
    def test_threshold_density_keeps_requested_fraction(self):
        rng = np.random.default_rng(0)
        A = rng.random((20, 20)); W = np.triu(A, 1); W = W + W.T
        for p in (0.05, 0.2, 0.5, 1.0):
            Wp, tau = threshold_density(W, p)
            self.assertEqual(int((Wp > 0).sum() // 2), int(round(p * 190)))
        with self.assertRaises(ValueError):
            threshold_density(W, 0.0)

    def test_scan_is_monotone_and_beta1_matches(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(60, 25)); X[:, 1] += X[:, 0]; X[:, 2] += X[:, 0]
        from sheafomics import full_weights
        Wf = full_weights(X, "spearman", "abs")
        sc = spectral_scan(Wf, (0.05, 0.1, 0.2, 0.3), loops=True)
        self.assertTrue(sc["edges"].is_monotonic_increasing)
        self.assertTrue(sc["trace"].is_monotonic_increasing)
        self.assertTrue((sc["components"].diff().dropna() <= 0).all())     # components only merge
        Wp, _ = threshold_density(Wf, 0.1)
        self.assertEqual(int(sc.loc[sc["density"] == 0.1, "beta1"].iloc[0]), betti(clique_complex(Wp))[1])

    def blocks(self, m, structured, rng):
        z = rng.normal(size=(m, 2))
        X = rng.normal(size=(m, 24))
        if structured:
            X[:, :12] += 1.5 * z[:, [0]]
            X[:, 12:] += 1.5 * z[:, [1]]
        return pd.DataFrame(X, columns=[f"g{i}" for i in range(24)])

    def test_detects_a_structural_difference(self):
        rng = np.random.default_rng(0)
        X = pd.concat([self.blocks(60, False, rng), self.blocks(60, True, rng)], ignore_index=True)
        groups = ["Normal"] * 60 + ["Disease"] * 60
        res = compare_scans(X, groups, densities=(0.1, 0.2, 0.3), metrics=("gap", "trace", "components"),
                            n_perm=60, seed=0)
        p = res.stats.set_index("metric")["p"]
        self.assertLess(min(p["gap"], p["trace"]), 0.05)
        self.assertEqual(set(res.curves["group"]), {"Normal", "Disease"})

    def test_null_is_not_rejected_too_often(self):
        rej = 0
        for seed in range(5):
            rng = np.random.default_rng(100 + seed)
            X = pd.concat([self.blocks(60, True, rng), self.blocks(60, True, rng)], ignore_index=True)
            res = compare_scans(X, ["Normal"] * 60 + ["Disease"] * 60, densities=(0.1, 0.2, 0.3),
                                metrics=("gap", "trace"), n_perm=60, seed=seed)
            rej += res.stats.set_index("metric").loc["trace", "p"] < 0.05
        self.assertLessEqual(rej, 2)

    def test_input_errors(self):
        X = pd.DataFrame(np.random.default_rng(0).normal(size=(20, 6)))
        with self.assertRaises(ValueError):
            compare_scans(X, ["a"] * 10 + ["b"] * 5 + ["c"] * 5)
        with self.assertRaises(ValueError):
            compare_scans(X, ["a"] * 10 + ["b"] * 10, metrics=("nope",))
        with self.assertRaises(ValueError):
            compare_scans(X, ["a"] * 10 + ["b"] * 10, metrics=("beta1",))
        with self.assertRaises(ValueError):
            compare_scans(X, ["a"] * 17 + ["b"] * 3)


class TestSparseAndAnnData(unittest.TestCase):
    def test_sparse_spectrum_matches_dense(self):
        rng = np.random.default_rng(3)
        n = 300
        A = np.triu((rng.random((n, n)) < 0.04) * rng.uniform(0.2, 1.0, (n, n)), 1)
        net = Network(A + A.T, [str(i) for i in range(n)])
        d, s = net.stats(sparse=False), net.stats(sparse=True)
        for k in ("gap", "lambda_max", "eigen_ratio", "gap_sym"):
            self.assertAlmostEqual(d[k], s[k], delta=1e-6 * max(1.0, abs(d[k])), msg=k)
        self.assertTrue(np.isnan(s["kirchhoff"]))

    def test_from_anndata_like_object(self):
        class Obs(dict):
            pass

        class Fake:
            def __init__(self):
                rng = np.random.default_rng(0)
                self.X = sp.csr_matrix(np.abs(rng.normal(size=(6, 3))))
                self.layers = {"protein": rng.normal(size=(6, 3))}
                self.var_names = ["A", "B", "C"]
                self.obs_names = [f"c{i}" for i in range(6)]
                self.obs = pd.DataFrame({"cond": ["N", "N", "N", "D", "D", "D"]}, index=self.obs_names)
        d = Dataset.from_anndata(Fake(), {"RNA": None, "PROT": "protein"}, group_key="cond")
        self.assertEqual(d.stalks["A"], ["RNA", "PROT"])
        self.assertEqual(d.X.shape, (6, 6))
        self.assertEqual(sorted(d.groups.unique()), ["D", "N"])


class TestScanCli(unittest.TestCase):
    def test_scan_command_and_validation(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            cfg = write_example(t, m=40, seed=0)
            import json
            c = json.loads(Path(cfg).read_text())
            c["scan"] = {"layer": "RNA", "densities": [0.2, 0.5], "permutations": 20}
            (t / "scan.json").write_text(json.dumps(c))
            out, err = StringIO(), StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(main(["scan", str(t / "scan.json")]), 0)
            self.assertIn("Normal vs Disease", out.getvalue())
            for f in ("scan_curves.csv", "scan_stats.csv", "scan_summary.md") + \
                    (("scan.png",) if importlib.util.find_spec("matplotlib") else ()):
                self.assertTrue((t / "results" / f).exists(), f)
            c["scan"]["densities"] = [0.5]
            (t / "bad.json").write_text(json.dumps(c))
            with redirect_stderr(err):
                self.assertEqual(main(["scan", str(t / "bad.json")]), 2)
            self.assertIn("densities", err.getvalue())


if __name__ == "__main__":
    unittest.main()
