import unittest
import warnings

import numpy as np
import pandas as pd

from sheafomics import (compare_wgcna, pick_soft_threshold, scale_free_fit, soft_threshold_scan,
                      topological_overlap, wgcna_adjacency)


def blocks(m, rng, genes=24, load=(1.5, 1.5)):
    z = rng.normal(size=(m, 2))
    X = rng.normal(size=(m, genes))
    X[:, : genes // 2] += load[0] * z[:, [0]]
    X[:, genes // 2:] += load[1] * z[:, [1]]
    return X


def table(A, B):
    return pd.DataFrame(np.vstack([A, B]), columns=[f"g{i}" for i in range(A.shape[1])])


class TestAdjacencyAndTOM(unittest.TestCase):
    def test_adjacency_types(self):
        R = np.array([[1.0, 0.5, -0.5], [0.5, 1.0, 0.2], [-0.5, 0.2, 1.0]])
        u = wgcna_adjacency(R, 2, "unsigned")
        s = wgcna_adjacency(R, 2, "signed")
        h = wgcna_adjacency(R, 2, "signed hybrid")
        for A in (u, s, h):
            self.assertTrue(np.all(np.diag(A) == 0))
        self.assertAlmostEqual(u[0, 2], 0.25)
        self.assertAlmostEqual(s[0, 1], 0.75 ** 2)
        self.assertAlmostEqual(s[0, 2], 0.25 ** 2)
        self.assertEqual(h[0, 2], 0.0)
        self.assertAlmostEqual(h[0, 1], 0.25)
        with self.assertRaises(ValueError):
            wgcna_adjacency(R, 2, "nope")

    def test_tom_of_a_path_matches_the_hand_computation(self):
        A = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)      # path 0 - 1 - 2
        T = topological_overlap(A)
        # TOM_02 = (a01 a12 + 0) / (min(1, 1) + 1 - 0) = 1/2 ; TOM_01 = (0 + 1) / (min(1, 2) + 1 - 1) = 1
        np.testing.assert_allclose(T, [[1, 1, 0.5], [1, 1, 1], [0.5, 1, 1]])

    def test_tom_of_a_complete_graph_is_one(self):
        A = np.ones((5, 5)) - np.eye(5)
        np.testing.assert_allclose(topological_overlap(A), np.ones((5, 5)))

    def test_tom_matches_the_explicit_formula_on_a_weighted_network(self):
        rng = np.random.default_rng(0)
        n = 7
        A = np.triu(rng.random((n, n)) ** 3, 1)
        A = A + A.T
        k = A.sum(1)
        T = topological_overlap(A)
        for i in range(n):
            for j in range(n):
                if i == j:
                    self.assertEqual(T[i, j], 1.0)
                    continue
                l_ij = sum(A[i, u] * A[u, j] for u in range(n) if u not in (i, j))
                want = (l_ij + A[i, j]) / (min(k[i], k[j]) + 1 - A[i, j])
                self.assertAlmostEqual(T[i, j], want, places=12)
        self.assertTrue(np.allclose(T, T.T))
        self.assertTrue((T >= 0).all() and (T <= 1 + 1e-12).all())

    def test_tom_input_errors(self):
        with self.assertRaises(ValueError):
            topological_overlap(np.ones((3, 3)))                     # non-zero diagonal
        with self.assertRaises(ValueError):
            topological_overlap(np.zeros((3, 4)))


class TestScaleFree(unittest.TestCase):
    def test_power_law_has_a_good_negative_slope_fit(self):
        k = np.random.default_rng(0).pareto(1.5, 4000) + 1.0
        s, slope, r2 = scale_free_fit(k)
        self.assertLess(slope, 0)
        self.assertGreater(s, 0.8)
        self.assertAlmostEqual(s, r2)

    def test_rising_frequency_gets_a_negative_signed_fit(self):
        k = np.repeat(np.arange(1.0, 11.0), np.arange(1, 11) * 5)   # more genes at higher connectivity
        s, slope, r2 = scale_free_fit(k)
        self.assertGreater(slope, 0)
        self.assertLess(s, 0)
        self.assertAlmostEqual(s, -r2)

    def test_degenerate_input_gives_nan(self):
        for k in (np.ones(20), np.array([1.0, 2.0])):
            self.assertTrue(np.isnan(scale_free_fit(k)[0]))

    def test_scan_and_pick(self):
        rng = np.random.default_rng(1)
        X = blocks(80, rng, 30, (1.0, 1.0))
        R = np.corrcoef(X, rowvar=False)
        sc = soft_threshold_scan(R, powers=(1, 2, 4, 8))
        self.assertEqual(list(sc["power"]), [1, 2, 4, 8])
        self.assertTrue(sc["mean_k"].is_monotonic_decreasing)         # higher power, weaker adjacency
        self.assertIsNone(pick_soft_threshold(sc, r2_cut=2.0))
        fake = pd.DataFrame({"power": [1, 2, 3], "sft_r2": [0.2, 0.9, 0.95]})
        self.assertEqual(pick_soft_threshold(fake, 0.85), 2)           # lowest power above the cut


class TestCompareWgcna(unittest.TestCase):
    def test_detects_a_structural_difference_and_names_the_genes(self):
        rng = np.random.default_rng(0)
        A, B = blocks(80, rng, load=(1.5, 1.5)), blocks(80, rng, load=(1.5, 0.0))   # block 2 loses its structure
        res = compare_wgcna(table(A, B), ["Normal"] * 80 + ["Disease"] * 80, power=3, n_perm=100, seed=0)
        p = res.stats.set_index("statistic")["p"]
        self.assertLess(p["adjacency distance"], 0.05)
        self.assertLess(p["TOM distance"], 0.05)
        self.assertLess(res.stats.set_index("statistic").loc["mean connectivity", "difference (other - reference)"], 0)
        flagged = set(res.significant()["gene"])
        self.assertGreaterEqual(len(flagged), 6)
        self.assertTrue(flagged <= {f"g{i}" for i in range(12, 24)}, flagged)
        self.assertEqual(res.reference, "Normal")
        self.assertEqual(res.params["power"], 3.0)

    def test_null_and_mean_shift_are_not_rejected_too_often(self):
        rej_plain = rej_shift = 0
        for seed in range(6):
            rng = np.random.default_rng(300 + seed)
            A, B = blocks(50, rng), blocks(50, rng)
            g = ["Normal"] * 50 + ["Disease"] * 50
            kw = dict(power=4, n_perm=60, seed=seed, tom=False)
            plain = compare_wgcna(table(A, B), g, **kw).stats.set_index("statistic")["p"]
            moved = compare_wgcna(table(A, B + 2.0 * np.sign(rng.normal(size=24))), g, **kw).stats.set_index("statistic")["p"]
            rej_plain += plain["adjacency distance"] < 0.05
            rej_shift += moved["adjacency distance"] < 0.05
        self.assertLessEqual(rej_plain, 1)
        self.assertLessEqual(rej_shift, 1)

    def test_centering_makes_the_result_independent_of_a_mean_shift(self):
        rng = np.random.default_rng(5)
        A, B = blocks(40, rng), blocks(40, rng)
        g = ["Normal"] * 40 + ["Disease"] * 40
        shift = rng.normal(0, 3.0, 24)
        a = compare_wgcna(table(A, B), g, power=4, n_perm=30, seed=1)
        b = compare_wgcna(table(A, B + shift), g, power=4, n_perm=30, seed=1)
        np.testing.assert_array_equal(a.stats["p"], b.stats["p"])
        np.testing.assert_allclose(a.genes["k_diff"], b.genes["k_diff"], atol=1e-9)
        c = compare_wgcna(table(A, B + shift), g, power=4, n_perm=30, seed=1, center=False)
        self.assertFalse(c.params["center"])

    def test_power_selection_and_fallback(self):
        rng = np.random.default_rng(2)
        A, B = blocks(40, rng), blocks(40, rng)
        g = ["Normal"] * 40 + ["Disease"] * 40
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = compare_wgcna(table(A, B), g, r2_cut=2.0, fallback_power=5, n_perm=20)
        self.assertEqual(res.power, 5.0)
        self.assertFalse(res.params["power_given"])
        self.assertTrue(any("fallback_power" in str(x.message) for x in w))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            given = compare_wgcna(table(A, B), g, power=3, n_perm=20)
        self.assertTrue(given.params["power_given"])
        self.assertEqual(len(given.power_scan), 15)                   # WGCNA's default grid: 1..10, 12..20

    def test_signed_networks_and_spearman_run(self):
        rng = np.random.default_rng(3)
        A, B = blocks(30, rng, 12), blocks(30, rng, 12)
        for nt in ("signed", "signed hybrid"):
            res = compare_wgcna(table(A, B), ["N"] * 30 + ["D"] * 30, power=6, network_type=nt, method="spearman",
                                n_perm=20, reference="N")
            self.assertTrue(np.isfinite(res.stats["p"]).all())

    def test_missing_values_are_tolerated(self):
        rng = np.random.default_rng(4)
        M = np.vstack([blocks(40, rng), blocks(40, rng)])
        M[rng.random(M.shape) < 0.03] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = compare_wgcna(pd.DataFrame(M, columns=[f"g{i}" for i in range(24)]),
                                ["Normal"] * 40 + ["Disease"] * 40, power=4, n_perm=20)
        self.assertTrue(np.isfinite(res.genes["k_diff"]).all())

    def test_reproducible_and_input_errors(self):
        rng = np.random.default_rng(6)
        X = table(blocks(20, rng, 8), blocks(20, rng, 8))
        g = ["Normal"] * 20 + ["Disease"] * 20
        a = compare_wgcna(X, g, power=3, n_perm=20, seed=4).stats["p"].to_list()
        b = compare_wgcna(X, g, power=3, n_perm=20, seed=4).stats["p"].to_list()
        self.assertEqual(a, b)
        with self.assertRaises(ValueError):
            compare_wgcna(X, ["a"] * 20 + ["b"] * 10 + ["c"] * 10, power=3)
        with self.assertRaises(ValueError):
            compare_wgcna(X, g, power=3, network_type="bogus")
        with self.assertRaises(ValueError):
            compare_wgcna(X, g, power=3, reference="Healthy")
        with self.assertRaises(ValueError):
            compare_wgcna(X, ["a"] * 37 + ["b"] * 3, power=3)
        with self.assertRaises(ValueError):
            compare_wgcna(X, g, power=-1)


if __name__ == "__main__":
    unittest.main()
