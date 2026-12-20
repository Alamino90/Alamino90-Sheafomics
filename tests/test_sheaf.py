import unittest

import numpy as np
import pandas as pd

from sheafomics import Dataset, Sheaf, central_dogma


def triangle(signs):
    """Three genes with one layer each, a triangle with the given edge signs."""
    sh = Sheaf({"A": ["RNA"], "B": ["RNA"], "C": ["RNA"]})
    sh.add_between("A", "B", signs[0], ("RNA",))
    sh.add_between("B", "C", signs[1], ("RNA",))
    sh.add_between("A", "C", signs[2], ("RNA",))
    return sh


class TestSheaf(unittest.TestCase):
    def test_balanced_triangle_has_one_global_section(self):
        sh = triangle([+1, -1, -1])                        # product of signs = +1
        _, s = sh.stats(np.ones(3))
        self.assertEqual(s["dim_kernel"], 1)

    def test_frustrated_triangle_has_none(self):
        sh = triangle([+1, +1, -1])                        # product of signs = -1
        _, s = sh.stats(np.ones(3))
        self.assertEqual(s["dim_kernel"], 0)
        self.assertGreater(s["gap"], 0)

    def test_laplacian_equals_delta_transpose_w_delta(self):
        sh = triangle([+1, -1, -1])
        w = np.array([0.5, 1.0, 2.0])
        D = sh.delta.toarray()
        np.testing.assert_allclose(sh.laplacian(w).toarray(), D.T @ np.diag(w) @ D)
        self.assertTrue(all(sh.check(w).values()))

    def test_global_section_has_zero_energy(self):
        sh = triangle([+1, -1, -1])
        w = np.ones(3)
        x = np.array([[1.0, 1.0, -1.0]])                   # A=B, B=-C, A=-C  -> consistent
        data = Dataset(pd.DataFrame(x, columns=pd.MultiIndex.from_tuples(sh.coords)))
        rowE, total, _ = sh.energies(data, w)
        np.testing.assert_allclose(total, 0.0, atol=1e-12)

    def test_energy_matches_quadratic_form(self):
        rng = np.random.default_rng(0)
        sh = triangle([+1, -1, -1])
        w = np.array([0.3, 0.9, 1.4])
        X = rng.normal(size=(5, 3))
        data = Dataset(pd.DataFrame(X, columns=pd.MultiIndex.from_tuples(sh.coords)))
        _, total, _ = sh.energies(data, w)
        L = sh.laplacian(w).toarray()
        np.testing.assert_allclose(total, np.einsum("si,ij,sj->s", X, L, X), atol=1e-12)

    def test_variable_stalks_and_missing_layers(self):
        stalks = {"G1": ["CNV", "RNA", "PROT"], "G2": ["RNA"], "G3": ["RNA", "PROT"]}
        sh = central_dogma(stalks, [("G1", "G2", +1), ("G2", "G3", -1)])
        self.assertEqual(len(sh.coords), 6)
        # G1: CNV->RNA, RNA->PROT; G3: RNA->PROT; between: G1-G2 [RNA], G2-G3 [RNA]; PROT not shared with G2
        self.assertEqual(sorted(sh.labels), sorted(["G1: CNV->RNA", "G1: RNA->PROT", "G3: RNA->PROT",
                                                    "G1-G2 [RNA]", "G2-G3 [RNA]"]))
        with self.assertRaises(ValueError):
            central_dogma(stalks, [("G1", "G9", +1)])        # unknown node
        with self.assertRaises(ValueError):
            central_dogma({"A": ["CNV"], "B": ["METH"]}, [("A", "B", 1)])   # nothing shared

    def test_missing_values_are_ignored_not_propagated(self):
        sh = triangle([+1, -1, -1])
        X = pd.DataFrame([[1.0, np.nan, -1.0], [1.0, 1.0, -1.0]], columns=pd.MultiIndex.from_tuples(sh.coords))
        data = Dataset(X)
        rowE, total, _ = sh.energies(data, np.ones(3))
        self.assertTrue(np.all(np.isfinite(total)))
        self.assertAlmostEqual(total[1], 0.0)

    def test_sign_audit_cycle_vs_bridge(self):
        sh = triangle([+1, -1, -1])
        out = sh.sign_audit(np.ones(3)).set_index("edge")["lambda_min_after_flip"]
        self.assertTrue((out > 1e-6).all())                 # every triangle edge is on a cycle
        # path (no cycle): flipping is harmless
        p = Sheaf({"A": ["RNA"], "B": ["RNA"], "C": ["RNA"]})
        p.add_between("A", "B", +1, ("RNA",)); p.add_between("B", "C", -1, ("RNA",))
        np.testing.assert_allclose(p.sign_audit(np.ones(2))["lambda_min_after_flip"], 0, atol=1e-9)

    def test_fit_weights_recovers_correlation(self):
        rng = np.random.default_rng(3)
        a = rng.normal(size=500)
        X = pd.DataFrame({("A", "RNA"): a, ("B", "RNA"): 0.8 * a + 0.6 * rng.normal(size=500),
                          ("C", "RNA"): rng.normal(size=500)})
        X.columns = pd.MultiIndex.from_tuples(X.columns)
        sh = Sheaf({"A": ["RNA"], "B": ["RNA"], "C": ["RNA"]})
        sh.add_between("A", "B", +1, ("RNA",)); sh.add_between("A", "C", +1, ("RNA",))
        w, r = sh.fit_weights(Dataset(X))
        self.assertAlmostEqual(w[0], 0.8, delta=0.06)
        self.assertLess(w[1], 0.15)

    def test_validation(self):
        with self.assertRaises(ValueError):
            Sheaf({"A": ["RNA", "RNA"]})
        sh = Sheaf({"A": ["RNA"], "B": ["RNA"]})
        with self.assertRaises(ValueError):
            sh.add_relation(("A", "RNA"), ("A", "RNA"), 1)
        with self.assertRaises(ValueError):
            sh.add_relation(("A", "RNA"), ("B", "RNA"), 2)
        with self.assertRaises(ValueError):
            sh.delta  # noqa: B018                           # no relations yet
        sh.add_between("A", "B", 1, ("RNA",))
        with self.assertRaises(ValueError):
            sh.laplacian(np.array([-1.0]))                   # negative weight


class TestDataset(unittest.TestCase):
    def test_from_layers_handles_different_node_sets(self):
        idx = [f"s{i}" for i in range(10)]
        rna = pd.DataFrame(np.random.default_rng(0).normal(size=(10, 3)), index=idx, columns=list("ABC"))
        prot = pd.DataFrame(np.random.default_rng(1).normal(size=(10, 2)), index=idx, columns=list("AB"))
        d = Dataset.from_layers({"RNA": rna, "PROT": prot})
        self.assertEqual(d.stalks, {"A": ["RNA", "PROT"], "B": ["RNA", "PROT"], "C": ["RNA"]})

    def test_pooled_standardiser_shared_between_groups(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(20, 2)),
                         columns=pd.MultiIndex.from_tuples([("A", "RNA"), ("B", "RNA")]))
        d = Dataset(X, ["N"] * 10 + ["D"] * 10)
        z, st = d.standardise()
        np.testing.assert_allclose(z.X.mean().to_numpy(), 0, atol=1e-12)
        sub, _ = d.subset(d.groups.eq("N").to_numpy()).standardise(standardiser=st)
        np.testing.assert_allclose(sub.X.to_numpy(), z.X.iloc[:10].to_numpy())

    def test_bad_columns(self):
        with self.assertRaises(ValueError):
            Dataset(pd.DataFrame(np.zeros((2, 2)), columns=["a", "b"]))


if __name__ == "__main__":
    unittest.main()
