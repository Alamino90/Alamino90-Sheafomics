import unittest

import numpy as np
import pandas as pd

from sheafomics import Network, transform_weights
from sheafomics.normalise import strongest_fraction_mask, top_k_mask


class TestNetwork(unittest.TestCase):
    def path3(self):
        W = np.array([[0, .8, 0], [.8, 0, .4], [0, .4, 0]])
        return Network(W, ["A", "B", "C"])

    def test_three_gene_example_matches_paper(self):
        net = self.path3()
        lam = np.linalg.eigvalsh(net.laplacian().toarray())
        np.testing.assert_allclose(lam, [0, 1.2 - 0.4 * np.sqrt(3), 1.2 + 0.4 * np.sqrt(3)], atol=1e-12)
        s = net.stats()
        self.assertAlmostEqual(s["trace"], 2.4)
        self.assertAlmostEqual(s["eigen_ratio"], 2 + np.sqrt(3), places=9)
        # matrix-tree theorem: product of non-zero eigenvalues = n * weighted spanning trees
        self.assertAlmostEqual(lam[1] * lam[2], 3 * 0.8 * 0.4, places=12)

    def test_laplacian_properties(self):
        rng = np.random.default_rng(1)
        X = pd.DataFrame(rng.normal(size=(40, 12)), columns=[f"g{i}" for i in range(12)])
        X["g1"] += X["g0"]
        net = Network.from_correlation(X, method="spearman", weights="minmax", density=0.3)
        L = net.laplacian().toarray()
        np.testing.assert_allclose(L.sum(axis=1), 0, atol=1e-12)          # rows sum to 0
        self.assertGreaterEqual(np.linalg.eigvalsh(L)[0], -1e-10)           # PSD
        self.assertLessEqual(np.linalg.eigvalsh(net.laplacian(normalised=True).toarray())[-1], 2 + 1e-9)
        self.assertGreater(net.n_edges, 0)

    def test_components_equal_zero_eigenvalues(self):
        W = np.zeros((6, 6))
        for i, j in [(0, 1), (1, 2), (3, 4)]:
            W[i, j] = W[j, i] = 1.0
        net = Network(W, list("abcdef"))
        ncomp, _ = net.components()
        zeros = int((np.linalg.eigvalsh(net.laplacian().toarray()) < 1e-10).sum())
        self.assertEqual(ncomp, 3)
        self.assertEqual(zeros, 3)
        self.assertEqual(net.largest_component().n, 3)

    def test_energy_of_constant_profile_is_zero_and_matches_formula(self):
        net = self.path3()
        self.assertAlmostEqual(net.energy(np.ones(3)), 0.0)
        x = np.array([2.0, 1.0, -1.0])
        self.assertAlmostEqual(net.energy(x), 0.8 * 1 + 0.4 * 4)               # = 2.4
        df = pd.DataFrame([x, np.ones(3)], columns=["A", "B", "C"])
        np.testing.assert_allclose(net.energy(df).to_numpy(), [2.4, 0.0], atol=1e-12)

    def test_density_controls_edge_count(self):
        rng = np.random.default_rng(2)
        X = pd.DataFrame(rng.normal(size=(60, 20)), columns=[f"g{i}" for i in range(20)])
        net = Network.from_correlation(X, density=0.1)
        self.assertAlmostEqual(net.n_edges, 19, delta=2)       # 10% of 190 pairs

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            Network(np.array([[0, 1], [2, 0]]), ["a", "b"])            # not symmetric
        with self.assertRaises(ValueError):
            Network(np.array([[0, -1], [-1, 0]]), ["a", "b"])          # negative weights
        with self.assertRaises(ValueError):
            Network(np.array([[1, 0], [0, 0]]), ["a", "b"])            # self-loop
        with self.assertRaises(ValueError):
            Network(np.zeros((2, 2)), ["a", "a"])                      # duplicate names

    def test_from_edgelist(self):
        df = pd.DataFrame({"source": ["a", "b"], "target": ["b", "c"], "weight": [0.8, 0.4]})
        net = Network.from_edgelist(df)
        self.assertEqual(net.nodes, ["a", "b", "c"])
        self.assertAlmostEqual(net.stats()["trace"], 2.4)
        with self.assertRaises(ValueError):
            Network.from_edgelist(pd.DataFrame({"source": ["a", "b"], "target": ["b", "a"]}))   # duplicate


class TestNormalise(unittest.TestCase):
    def test_rules_ranges(self):
        a = np.array([0.1, 0.2, 0.5, 0.9, 0.3])
        mm = transform_weights(a, "minmax")
        self.assertEqual((mm.min(), mm.max()), (0.0, 1.0))
        self.assertAlmostEqual(transform_weights(a, "max").max(), 1.0)
        r = transform_weights(a, "rank")
        np.testing.assert_allclose(np.sort(r), np.arange(1, 6) / 5)
        self.assertTrue(np.all(np.diff(transform_weights(np.sort(a), "fisher")) > 0))
        np.testing.assert_allclose(transform_weights(a, "power", beta=2), a ** 2)
        self.assertTrue(transform_weights(np.array([0.5, 0.5]), "minmax").sum() == 0)   # no division by zero
        with self.assertRaises(ValueError):
            transform_weights(a, "nope")


if __name__ == "__main__":
    unittest.main()


class TestDensityTies(unittest.TestCase):
    """Ties at the density cut-off never change the number of edges."""

    def test_top_k_mask_takes_exactly_k_and_cuts_ties_in_position_order(self):
        mask, kth = top_k_mask(np.ones(10), 4)
        self.assertEqual(np.flatnonzero(mask).tolist(), [0, 1, 2, 3]); self.assertEqual(kth, 1.0)
        mask, kth = top_k_mask(np.array([0.1, 0.5, 0.9, 0.5, 0.5, 0.2, 0.8]), 4)     # 0.9, 0.8 + two of the three 0.5
        self.assertEqual(np.flatnonzero(mask).tolist(), [1, 2, 3, 6]); self.assertEqual(kth, 0.5)
        self.assertEqual(int(top_k_mask(np.ones(5), 0)[0].sum()), 0)
        self.assertEqual(int(top_k_mask(np.ones(5), 99)[0].sum()), 5)                   # k is clipped to the number of values

    def test_without_ties_the_quantile_rule_is_reproduced(self):
        rng = np.random.default_rng(0)
        for m in (45, 190, 780):
            w = rng.random(m)
            for d in (0.05, 0.1, 0.3, 0.5, 0.9):
                np.testing.assert_array_equal(strongest_fraction_mask(w, d)[0], w > np.quantile(w, 1.0 - d), f"m={m} d={d}")

    def test_the_count_does_not_depend_on_the_data_at_exact_boundaries(self):
        """0.2 x 10 is exactly 2: the same (pairs, density) must give the same number of edges for every dataset."""
        for m, d in ((11, 0.8), (21, 0.9), (16, 0.8)):
            counts = {int(strongest_fraction_mask(np.random.default_rng(s).random(m), d)[0].sum()) for s in range(60)}
            self.assertEqual(len(counts), 1, (m, d, counts))
        self.assertEqual(int(strongest_fraction_mask(np.random.default_rng(0).random(11), 0.8)[0].sum()), 8)

    def test_density_one_keeps_every_pair(self):
        for m in (1, 2, 45, 190):
            self.assertEqual(int(strongest_fraction_mask(np.random.default_rng(m).random(m), 1.0)[0].sum()), m)
        self.assertEqual(int(strongest_fraction_mask(np.ones(45), 1.0)[0].sum()), 45)       # also when everything ties
        rng = np.random.default_rng(6)
        X = pd.DataFrame(rng.normal(size=(30, 8)), columns=[f"g{i}" for i in range(8)])
        net = Network.from_correlation(X, method="pearson", weights="abs", density=1.0)
        self.assertEqual(net.n_edges, 28)                  # all 8 x 7 / 2 pairs, the weakest included

    def test_density_outside_zero_one_is_rejected(self):
        for d in (-0.1, 1.5):
            with self.assertRaises(ValueError):
                strongest_fraction_mask(np.ones(5), d)

    def test_network_from_correlation_with_many_ties(self):
        """Three samples give Spearman values in {-1, -0.5, 0.5, 1}: massive ties at every cut-off."""
        rng = np.random.default_rng(2)
        X = pd.DataFrame(rng.normal(size=(3, 10)), columns=[f"g{i}" for i in range(10)])
        iu = np.triu_indices(10, 1)
        for d, k in ((0.1, 5), (0.3, 14), (0.5, 22), (0.9, 40)):            # k = pairs above the interpolated quantile of 45
            net = Network.from_correlation(X, method="spearman", weights="abs", density=d)
            w = net.W.toarray()[iu]
            self.assertEqual(int((w > 0).sum()), k, d)
            strength = np.abs(X.corr("spearman").to_numpy()[iu])
            self.assertGreaterEqual(strength[w > 0].min(), strength[w == 0].max())     # every kept pair >= every dropped pair
            again = Network.from_correlation(X, method="spearman", weights="abs", density=d)
            np.testing.assert_array_equal(net.W.toarray(), again.W.toarray())                    # deterministic

    def test_explicit_tau_is_unchanged(self):
        rng = np.random.default_rng(4)
        X = pd.DataFrame(rng.normal(size=(40, 8)), columns=[f"g{i}" for i in range(8)])
        net = Network.from_correlation(X, method="pearson", weights="abs", tau=0.2)
        R = X.corr().abs().to_numpy(); iu = np.triu_indices(8, 1)
        np.testing.assert_allclose(net.W.toarray()[iu], np.where(R[iu] > 0.2, R[iu], 0.0))

