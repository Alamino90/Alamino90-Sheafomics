import json
import os
import tempfile
import unittest
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd

from sheafomics import (Dataset, compare_groups, compare_scans, full_weights, run_config, simulate_apoptosis,
                      validate_config, write_example)
from sheafomics.compare import center_within_groups
from sheafomics.corr import _pairwise_pearson, correlation_matrix, rank_columns
from sheafomics.sheaf import pair_correlation


def shifted_study(seed=0, m=40, shift=2.0):
    """Null study (effect = 0) whose second group has every coordinate moved by ``shift`` sd."""
    study = simulate_apoptosis(m=m, seed=seed, effect=0.0)
    data, _ = study.data.standardise()
    X = data.X.copy()
    dis = (data.groups == "Disease").to_numpy()
    X.loc[dis, :] = X.loc[dis, :].to_numpy() + shift
    return study, data, Dataset(X, data.groups)


def blocks(m, rng, genes=24, load=1.2):
    z = rng.normal(size=(m, 2))
    X = rng.normal(size=(m, genes))
    X[:, : genes // 2] += load * z[:, [0]]
    X[:, genes // 2:] += load * z[:, [1]]
    return X


class TestCentering(unittest.TestCase):
    def test_center_within_groups(self):
        rng = np.random.default_rng(0)
        M = rng.normal(5.0, 2.0, size=(12, 4))
        M[3, 1] = np.nan
        first = np.arange(12) < 7
        C = center_within_groups(M, first)
        for mask in (first, ~first):
            self.assertTrue(np.allclose(np.nanmean(C[mask], axis=0), 0.0, atol=1e-12))
        self.assertTrue(np.isnan(C[3, 1]))                       # missing values stay missing
        self.assertFalse(np.allclose(M, C))
        self.assertTrue(np.isclose(M[0, 0], M[0, 0]))            # input is not modified
        M2 = M.copy()
        center_within_groups(M, first)
        self.assertTrue(np.array_equal(M, M2, equal_nan=True))

    def test_all_missing_column_in_one_group_is_tolerated(self):
        M = np.random.default_rng(1).normal(size=(10, 3))
        M[:5, 2] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("error")                       # no RuntimeWarning leaks out
            C = center_within_groups(M, np.arange(10) < 5)
        self.assertTrue(np.isnan(C[:5, 2]).all())

    def test_sheaf_p_values_ignore_a_group_mean_shift(self):
        study, data, moved = shifted_study(seed=1)
        a = compare_groups(study.sheaf(), data, n_perm=40, seed=3)
        b = compare_groups(study.sheaf(), moved, n_perm=40, seed=3)
        self.assertEqual(a.params["center"], True)
        np.testing.assert_allclose(a.stats["difference (other - reference)"],
                                   b.stats["difference (other - reference)"], atol=1e-10)
        np.testing.assert_array_equal(a.stats["p"], b.stats["p"])
        np.testing.assert_array_equal(a.relations["p_w"], b.relations["p_w"])

    def test_without_centering_the_null_moves_with_the_shift(self):
        study, data, moved = shifted_study(seed=1)
        a = compare_groups(study.sheaf(), data, n_perm=40, seed=3, center=False)
        b = compare_groups(study.sheaf(), moved, n_perm=40, seed=3, center=False)
        # the observed statistics only use within-group correlations, so they agree ...
        np.testing.assert_allclose(a.stats["difference (other - reference)"],
                                   b.stats["difference (other - reference)"], atol=1e-10)
        # ... but the permutation null (and with it the p-values) depends on the shift
        self.assertFalse(np.array_equal(a.relations["p_w"], b.relations["p_w"]))

    def test_mean_shift_is_not_called_a_structural_difference(self):
        rejections = 0
        for seed in range(6):
            study, _, moved = shifted_study(seed=seed, m=60, shift=2.0)
            res = compare_groups(study.sheaf(), moved, n_perm=100, seed=seed)
            rejections += res.stats.set_index("statistic").loc["Frobenius distance", "p"] < 0.05
        self.assertLessEqual(rejections, 1)                       # nominal 5%; 0 of 100 seeds at 2 sd in validation

    def test_real_effects_are_still_detected_after_centering(self):
        study = simulate_apoptosis(m=100, seed=0, effect=1.0)
        data, _ = study.data.standardise()
        res = compare_groups(study.sheaf(), data, n_perm=100, seed=0)
        self.assertLess(res.stats.set_index("statistic").loc["Frobenius distance", "p"], 0.05)

    def test_scan_p_values_ignore_a_group_mean_shift(self):
        rng = np.random.default_rng(4)
        A, B = blocks(40, rng), blocks(40, rng)
        cols = [f"g{i}" for i in range(24)]
        groups = ["Normal"] * 40 + ["Disease"] * 40
        plain = pd.DataFrame(np.vstack([A, B]), columns=cols)
        moved = pd.DataFrame(np.vstack([A, B + rng.normal(0, 3.0, 24)]), columns=cols)
        kw = dict(densities=(0.1, 0.2, 0.3), metrics=("gap", "trace", "components"), n_perm=30, seed=2)
        for method in ("spearman", "pearson"):
            a = compare_scans(plain, groups, method=method, **kw)
            b = compare_scans(moved, groups, method=method, **kw)
            np.testing.assert_allclose(a.stats["area_between_curves"], b.stats["area_between_curves"], atol=1e-9)
            np.testing.assert_array_equal(a.stats["p"], b.stats["p"])
        c = compare_scans(moved, groups, center=False, **kw)
        self.assertFalse(c.params["center"])

    def test_scan_mean_shift_null_is_not_rejected_too_often(self):
        rej = 0
        for seed in range(6):
            rng = np.random.default_rng(200 + seed)
            A, B = blocks(50, rng, 30), blocks(50, rng, 30)
            X = pd.DataFrame(np.vstack([A, B + 2.0 * np.sign(rng.normal(size=30))]),
                             columns=[f"g{i}" for i in range(30)])
            res = compare_scans(X, ["Normal"] * 50 + ["Disease"] * 50, densities=(0.1, 0.2, 0.3),
                                metrics=("trace",), n_perm=40, seed=seed)
            rej += res.stats.set_index("metric").loc["trace", "p"] < 0.05
        self.assertLessEqual(rej, 1)

    def test_config_plumbing(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            cfg = json.loads(Path(write_example(t, m=20, seed=0)).read_text())
            cfg["compare"]["permutations"] = 20
            cfg["compare"]["center"] = False
            cfg["_base"] = str(t)
            out = run_config(cfg, outdir=t / "res")
            self.assertFalse(out.result.params["center"])
            run = json.loads((t / "res" / "run.json").read_text())
            self.assertFalse(run["params"]["center"])
            cfg["compare"]["center"] = "yes"
            with self.assertRaises(ValueError) as cm:
                validate_config(cfg)
            self.assertIn("center", str(cm.exception))
            sc = dict(cfg, scan={"center": 1})
            with self.assertRaises(ValueError):
                validate_config(sc, mode="scan")


class TestMissingValues(unittest.TestCase):
    def data(self, frac=0.05, seed=0, n=50, g=12):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(n, g))
        X[:, 1] += X[:, 0]
        X[:, 5] += X[:, 4]
        X[rng.random(X.shape) < frac] = np.nan
        return X

    def test_one_missing_value_does_not_remove_a_gene(self):
        X = np.random.default_rng(1).normal(size=(50, 8))
        X[:, 1] += X[:, 0]
        X[7, 0] = np.nan
        for method in ("pearson", "spearman"):
            W = full_weights(X, method, "abs")
            self.assertGreater(W[0].sum(), 0.0, method)           # a gene with one missing value keeps its edges
            self.assertGreater(W[0, 1], 0.5, method)              # the planted pair is still the strongest edge

    def test_matches_the_sheaf_path_pair_by_pair(self):
        X = self.data()
        n = X.shape[1]
        iu = np.triu_indices(n, 1)
        for method in ("pearson", "spearman"):
            W = full_weights(X, method, "abs")
            ref = np.abs(pair_correlation(X, iu[0], iu[1], method))
            np.testing.assert_allclose(W[iu], ref, atol=1e-10, err_msg=method)

    def test_complete_data_path_and_pairwise_path_agree(self):
        X = np.random.default_rng(3).normal(size=(40, 9))
        X[:, 2] += 0.7 * X[:, 3]
        np.testing.assert_allclose(_pairwise_pearson(X, 5), np.corrcoef(X, rowvar=False), atol=1e-12)
        np.testing.assert_allclose(correlation_matrix(X, "spearman"),
                                   np.corrcoef(rank_columns(X), rowvar=False), atol=1e-12)

    def test_complete_data_is_unchanged_from_0_3_0(self):
        from scipy.stats import rankdata
        X = np.random.default_rng(5).normal(size=(30, 10))
        R = np.nan_to_num(np.corrcoef(rankdata(X, axis=0), rowvar=False))
        iu = np.triu_indices(10, 1)
        W = full_weights(X, "spearman", "abs")
        np.testing.assert_array_equal(W[iu], np.abs(R[iu]))

    def test_pairs_with_too_little_overlap_and_dead_genes_are_reported(self):
        X = np.random.default_rng(2).normal(size=(30, 6))
        X[:, 3] = 1.0                                              # constant gene
        X[3:, 4] = np.nan                                          # only 3 observed values
        X[0, 0] = np.nan                                           # forces the missing-value path
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            W = full_weights(X, "pearson", "abs")
        self.assertEqual(W[3].sum(), 0.0)
        self.assertEqual(W[4].sum(), 0.0)
        self.assertGreater(W[0].sum(), 0.0)
        msgs = [str(x.message) for x in w if issubclass(x.category, UserWarning)]
        self.assertEqual(len(msgs), 1)
        self.assertIn("2 gene(s)", msgs[0])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            full_weights(X, "pearson", "abs", warn=False)          # silent on request

    def test_relaxing_min_overlap(self):
        X = np.random.default_rng(2).normal(size=(30, 4))
        X[:, 1] += X[:, 0]
        X[4:, 0] = np.nan                                          # 4 observed values
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertEqual(full_weights(X, "pearson", "abs")[0].sum(), 0.0)
            self.assertGreater(full_weights(X, "pearson", "abs", min_overlap=3)[0].sum(), 0.0)

    def test_input_errors(self):
        with self.assertRaises(ValueError):
            correlation_matrix(np.zeros((5, 3)), "kendall")
        with self.assertRaises(ValueError):
            correlation_matrix(np.zeros(5))

    def test_scan_with_missing_values_runs_and_reports_them(self):
        rng = np.random.default_rng(7)
        A, B = blocks(40, rng), blocks(40, rng)
        M = np.vstack([A, B])
        M[rng.random(M.shape) < 0.03] = np.nan
        X = pd.DataFrame(M, columns=[f"g{i}" for i in range(24)])
        with warnings.catch_warnings():
            warnings.simplefilter("error")                         # no warning storm from the permutation loop
            res = compare_scans(X, ["Normal"] * 40 + ["Disease"] * 40, densities=(0.1, 0.2, 0.3),
                                metrics=("gap", "trace"), n_perm=20, seed=0)
        self.assertEqual(res.params["n_missing_values"], int(np.isnan(M).sum()))
        self.assertTrue(np.isfinite(res.stats["p"]).all())


if __name__ == "__main__":
    unittest.main()
