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

from sheafomics import (Dataset, Sheaf, compare_groups, fdr_bh, load_config, run_config, signed_coexpression,
                      simulate_apoptosis, validate_config, write_example)
from sheafomics.cli import main
from sheafomics.io import load_edges, load_groups, orient


class TestFDR(unittest.TestCase):
    def test_bh_properties(self):
        p = np.array([0.001, 0.02, 0.03, 0.5, 0.9])
        q = fdr_bh(p)
        self.assertTrue(np.all(q >= p - 1e-12))
        self.assertTrue(np.all(q <= 1))
        self.assertTrue(np.all(np.diff(q[np.argsort(p)]) >= -1e-12))       # monotone in p
        np.testing.assert_allclose(fdr_bh([0.01]), [0.01])
        np.testing.assert_allclose(fdr_bh([0.01, 0.01, 0.01]), [0.01, 0.01, 0.01])


class TestRelationTests(unittest.TestCase):
    def test_detects_planted_relations_and_controls_null(self):
        st = simulate_apoptosis(m=150, seed=3)
        d, _ = st.data.standardise()
        res = compare_groups(st.sheaf(), d, n_perm=300, seed=0)
        sig = set(res.significant()["label"])
        for lab in ("BAX: RNA->PROT", "TP53: CNV->RNA", "MCL1: CNV->RNA", "CASP8: METH->RNA"):
            self.assertIn(lab, sig)
        false_alarms = 0
        for seed in range(5):
            st0 = simulate_apoptosis(m=150, seed=seed, effect=0.0)
            d0, _ = st0.data.standardise()
            r0 = compare_groups(st0.sheaf(), d0, n_perm=300, seed=seed)
            false_alarms += len(r0.significant())
        self.assertLessEqual(false_alarms, 3)         # 5 runs x 24 relations, BH at 5%

    def test_can_switch_off(self):
        st = simulate_apoptosis(m=30, seed=0)
        d, _ = st.data.standardise()
        res = compare_groups(st.sheaf(), d, n_perm=30, relation_tests=False)
        self.assertNotIn("q_w", res.relations)
        with self.assertRaises(ValueError):
            res.significant()


class TestIO(unittest.TestCase):
    def test_orientation_auto(self):
        df = pd.DataFrame(np.arange(12.0).reshape(3, 4), index=["s1", "s2", "s3"], columns=list("ABCD"))
        known = list("ABCD")
        self.assertEqual(list(orient(df, "auto", known).columns), list("ABCD"))
        self.assertEqual(list(orient(df.T, "auto", known).columns), list("ABCD"))   # genes in rows
        with self.assertRaises(ValueError):
            orient(df, "auto")
        with self.assertRaises(ValueError):
            orient(df, "sideways")

    def test_table_errors(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            pd.DataFrame({"a": ["x"], "b": ["y"]}).to_csv(t / "e.csv", index=False)
            with self.assertRaises(ValueError):
                load_edges(t / "e.csv")                                  # no source/target
            pd.DataFrame({"source": ["x"], "target": ["y"]}).to_csv(t / "e2.csv", index=False)
            with self.assertRaises(ValueError):
                load_edges(t / "e2.csv", require_sign=True)
            pd.DataFrame({"source": ["x", "y"], "target": ["y", "x"], "sign": [1, 1]}).to_csv(t / "e3.csv", index=False)
            with self.assertRaises(ValueError):
                load_edges(t / "e3.csv")                                 # duplicate undirected edge
            pd.DataFrame({"source": ["x"], "target": ["y"], "sign": [2]}).to_csv(t / "e4.csv", index=False)
            with self.assertRaises(ValueError):
                load_edges(t / "e4.csv")
            with self.assertRaises(FileNotFoundError):
                load_groups(t / "missing.csv")


class TestTemplate(unittest.TestCase):
    def test_signed_coexpression_recovers_signs(self):
        rng = np.random.default_rng(0)
        a = rng.normal(size=300)
        X = pd.DataFrame({"A": a, "B": a + 0.3 * rng.normal(size=300), "C": -a + 0.3 * rng.normal(size=300),
                          "D": rng.normal(size=300)})
        d = Dataset.from_layers({"RNA": X})
        sh, edges = signed_coexpression(d, "RNA", density=0.5, method="pearson")
        signs = {frozenset((u, v)): s for u, v, s in edges}
        self.assertEqual(signs[frozenset("AB")], 1)
        self.assertEqual(signs[frozenset("AC")], -1)
        self.assertEqual(signs[frozenset("BC")], -1)
        _, s = sh.stats(np.ones(len(sh.relations)))
        self.assertEqual(s["dim_kernel"], 1)               # the signed triangle A,B,C is balanced

    def test_signed_coexpression_with_many_ties_keeps_the_requested_number_of_pairs(self):
        rng = np.random.default_rng(2)
        X = pd.DataFrame(rng.normal(size=(3, 10)), columns=[f"g{i}" for i in range(10)])   # Spearman: only -1, -.5, .5, 1
        d = Dataset.from_layers({"RNA": X})
        _, edges = signed_coexpression(d, "RNA", density=0.3, method="spearman")
        self.assertEqual(len(edges), 14)                                                  # 0.3 of 45 pairs (above the quantile)
        _, again = signed_coexpression(d, "RNA", density=0.3, method="spearman")
        self.assertEqual(edges, again)                                                          # deterministic
        R = X.corr("spearman").to_numpy()[np.triu_indices(10, 1)]
        _, strict = signed_coexpression(d, "RNA", density=0.3, method="spearman", min_abs=0.7)  # the |corr| floor still applies
        self.assertEqual(len(strict), min(14, int((np.abs(R) == 1.0).sum())))

    def test_hyphenated_gene_names_work(self):
        sh = Sheaf({"HLA-A": ["RNA"], "HLA-B": ["RNA"]})
        sh.add_between("HLA-A", "HLA-B", +1, ("RNA",))
        self.assertEqual(sh.relations[0].a[0], "HLA-A")


class TestConfigAndCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.cfg = write_example(self.dir, m=60, seed=1)

    def tearDown(self):
        self.tmp.cleanup()

    def test_run_config_writes_report(self):
        cfg = load_config(self.cfg)
        cfg["compare"] = {"permutations": 40}
        out = run_config(cfg)
        for f in ("summary.md", "stats.csv", "relations.csv", "patient_energy.csv", "run.json") + \
                (("figure.png",) if importlib.util.find_spec("matplotlib") else ()):
            self.assertTrue((self.dir / "results" / f).exists(), f)
        meta = json.loads((self.dir / "results" / "run.json").read_text())
        self.assertEqual(meta["params"]["n_perm"], 40)
        self.assertEqual(meta["params"]["n_relations"], 24)
        self.assertIn("Frobenius", (self.dir / "results" / "summary.md").read_text())
        self.assertEqual(len(out.sheaf.coords), 17)

    def test_yaml_and_json_configs_agree(self):
        if not (self.dir / "config.yaml").exists():
            self.skipTest("PyYAML not installed")
        a = load_config(self.dir / "config.json"); b = load_config(self.dir / "config.yaml")
        self.assertEqual({k: v for k, v in a.items() if k != "_base"}, {k: v for k, v in b.items() if k != "_base"})

    def test_cli_example_check_run(self):
        d2 = self.dir / "cli"
        buf, err = StringIO(), StringIO()
        with redirect_stdout(buf), redirect_stderr(err):
            self.assertEqual(main(["example", str(d2), "--samples", "40"]), 0)
            self.assertEqual(main(["check", str(d2 / "config.json")]), 0)
            cfg = json.loads((d2 / "config.json").read_text()); cfg["compare"]["permutations"] = 25
            (d2 / "fast.json").write_text(json.dumps(cfg))
            self.assertEqual(main(["run", str(d2 / "fast.json")]), 0)
        self.assertIn("OK: 80 samples", buf.getvalue())
        self.assertTrue((d2 / "results" / "summary.md").exists())

    def test_cli_reports_errors_cleanly(self):
        err = StringIO()
        with redirect_stderr(err):
            self.assertEqual(main(["check", str(self.dir / "nope.json")]), 2)
        self.assertIn("error:", err.getvalue())

    def test_validation_messages(self):
        base = load_config(self.cfg)
        for patch, text in [({"template": "magic"}, "template"),
                            ({"data": {"layers": {}, "samples": "s.csv"}}, "layers"),
                            ({"weights": {"rule": "nope"}}, "rule"),
                            ({"compare": {"permutations": 3}}, "permutations"),
                            ({"edges": None}, "edges")]:
            cfg = dict(base); cfg.update(patch)
            with self.assertRaises(ValueError) as cm:
                validate_config(cfg)
            self.assertIn(text, str(cm.exception))

    def test_unknown_edge_nodes_error_or_drop(self):
        edges = pd.read_csv(self.dir / "edges.csv")
        edges.loc[len(edges)] = ["TP53", "GHOST", 1]
        edges.to_csv(self.dir / "edges.csv", index=False)
        cfg = load_config(self.cfg); cfg["compare"] = {"permutations": 20}
        with self.assertRaises(ValueError) as cm:
            run_config(cfg)
        self.assertIn("GHOST", str(cm.exception))
        cfg["data"]["on_missing_node"] = "drop"
        self.assertEqual(len(run_config(cfg).sheaf.relations), 24)

    def test_genes_in_rows_are_detected(self):
        for layer in ("rna", "prot", "cnv", "meth"):
            f = self.dir / f"{layer}.csv"
            pd.read_csv(f, index_col=0).T.to_csv(f)             # transpose: genes in rows
        cfg = load_config(self.cfg); cfg["compare"] = {"permutations": 20}
        out = run_config(cfg)
        self.assertEqual(len(out.sheaf.coords), 17)

    def test_missing_group_labels(self):
        s = pd.read_csv(self.dir / "samples.csv")
        s.iloc[:5].to_csv(self.dir / "samples.csv", index=False)
        with self.assertRaises(ValueError) as cm:
            run_config(self.cfg)
        self.assertIn("no group label", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
