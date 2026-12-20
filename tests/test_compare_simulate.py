import unittest

import numpy as np

from sheafomics import PLANTED, compare_groups, permutation_pvalue, simulate_apoptosis


def prepared(seed=0, effect=1.0, m=200):
    study = simulate_apoptosis(m=m, seed=seed, effect=effect)
    data, _ = study.data.standardise()
    return study, data


class TestSimulator(unittest.TestCase):
    def test_shape_and_layers(self):
        study = simulate_apoptosis(m=50, seed=1)
        X = study.data.X
        self.assertEqual(X.shape, (100, 17))
        self.assertEqual(sorted(study.data.groups.unique()), ["Disease", "Normal"])
        self.assertEqual(study.data.stalks["BAX"], ["RNA", "PROT"])
        self.assertEqual(len(study.sheaf().coords), 17)
        self.assertEqual(len(study.sheaf().relations), 24)

    def test_reproducible(self):
        a = simulate_apoptosis(m=30, seed=5).data.X
        b = simulate_apoptosis(m=30, seed=5).data.X
        self.assertTrue(a.equals(b))
        self.assertFalse(a.equals(simulate_apoptosis(m=30, seed=6).data.X))

    def test_planted_labels_exist_in_the_sheaf(self):
        labels = set(simulate_apoptosis(m=10).sheaf().labels)
        self.assertTrue(set(PLANTED) <= labels)

    def test_internal_checks_pass(self):
        study, data = prepared()
        sh = study.sheaf()
        w, r = sh.fit_weights(data)
        self.assertTrue(all(sh.check(w).values()))
        _, s = sh.stats(w)
        self.assertEqual(s["dim_kernel"], 1)                 # prior signs are mutually consistent
        self.assertLessEqual(s["max_sym"], 2 + 1e-9)


class TestComparison(unittest.TestCase):
    def test_pvalue_is_never_zero_and_has_the_right_range(self):
        null = np.zeros(99)
        self.assertAlmostEqual(permutation_pvalue(5.0, null), 1 / 100)
        self.assertAlmostEqual(permutation_pvalue(0.0, null), 1.0)

    def test_recovers_planted_changes(self):
        for seed in (0, 1, 2):
            study, data = prepared(seed)
            res = compare_groups(study.sheaf(), data, n_perm=200, seed=seed)
            frob_p = res.stats.set_index("statistic").loc["Frobenius distance", "p"]
            self.assertLess(frob_p, 0.05, f"seed {seed}")
            top6 = set(res.relations.sort_values("E_diff", ascending=False).head(6)["label"])
            self.assertGreaterEqual(len(top6 & set(PLANTED)), 4, f"seed {seed}: {top6}")
            # weights move in the planted direction
            rel = res.relations.set_index("label")
            self.assertGreater(rel.loc["TP53: CNV->RNA", "w_diff"], 0.2)
            self.assertLess(rel.loc["BAX: RNA->PROT", "w_diff"], -0.2)

    def test_null_simulation_does_not_reject_too_often(self):
        rejections = 0
        for seed in range(6):
            study, data = prepared(seed, effect=0.0, m=150)
            res = compare_groups(study.sheaf(), data, n_perm=200, seed=seed)
            rejections += res.stats.set_index("statistic").loc["Frobenius distance", "p"] < 0.05
        self.assertLessEqual(rejections, 2)                   # nominal rate 5%

    def test_same_seed_same_result(self):
        study, data = prepared(0, m=60)
        a = compare_groups(study.sheaf(), data, n_perm=50, seed=9).stats["p"].to_list()
        b = compare_groups(study.sheaf(), data, n_perm=50, seed=9).stats["p"].to_list()
        self.assertEqual(a, b)

    def test_input_errors(self):
        study, data = prepared(0, m=20)
        with self.assertRaises(ValueError):
            compare_groups(study.sheaf(), data, reference="Healthy")
        with self.assertRaises(ValueError):
            compare_groups(study.sheaf(), type(data)(data.X))          # no group labels

    def test_summary_text(self):
        study, data = prepared(0, m=40)
        txt = compare_groups(study.sheaf(), data, n_perm=20).summary()
        self.assertIn("Frobenius", txt)
        self.assertIn("reference = Normal", txt)


if __name__ == "__main__":
    unittest.main()
