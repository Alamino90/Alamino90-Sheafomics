"""Core regression: recorded reference numbers are reproduced, keep_null stores the nulls, reports work without matplotlib."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from _golden import compute
from _viz_fixtures import apoptosis

import sheafomics as sn
from sheafomics.compare import permutation_pvalue

HERE = Path(__file__).resolve().parent
ENV = {**os.environ, "PYTHONPATH": str(HERE.parent / "src")}
BLOCK = "import sys\nsys.modules['matplotlib'] = None\n"


def assert_close(test, a, b, path=""):
    if isinstance(a, dict):
        test.assertEqual(set(a), set(b), path)
        for k in a:
            assert_close(test, a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        test.assertEqual(len(a), len(b), path)
        for i, (x, y) in enumerate(zip(a, b)):
            assert_close(test, x, y, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        test.assertTrue(a is None and b is None or (a is not None and b is not None and np.isclose(a, b, rtol=1e-7, atol=1e-10)),
                        f"{path}: {a} != {b}")
    else:
        test.assertEqual(a, b, path)


class TestRecordedReferenceNumbers(unittest.TestCase):
    def test_golden_numbers(self):
        golden = json.loads((HERE / "golden_reference.json").read_text())
        now = compute(str(HERE / "golden_inputs.npz"))
        self.assertEqual(set(golden), set(now))
        for key in golden:
            with self.subTest(key):
                assert_close(self, golden[key], now[key], key)


class TestKeepNull(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study, cls.data, cls.sheaf, cls.base = apoptosis(m=40, seed=1, n_perm=30)
        cls.kept = sn.compare_groups(cls.sheaf, cls.data, reference="Normal", n_perm=30, seed=0, keep_null=True)

    def test_default_stores_nothing(self):
        self.assertEqual(self.base.null, {})

    def test_every_other_output_is_identical(self):
        import pandas as pd
        for name in ("stats", "relations", "patient_energy"):
            pd.testing.assert_frame_equal(getattr(self.kept, name), getattr(self.base, name))
        self.assertEqual(self.kept.patient, self.base.patient)
        self.assertEqual(self.kept.cohomology, self.base.cohomology)
        self.assertEqual(self.kept.params, self.base.params)

    def test_nulls_reproduce_the_reported_p_values(self):
        n = self.kept.null
        self.assertEqual(n["statistics"].shape, (30, 3))
        self.assertEqual(n["relations"].shape, (30, len(self.kept.relations)))
        obs = self.kept.stats["difference (other - reference)"].to_numpy()
        for k, two_sided in enumerate((True, True, False)):
            self.assertEqual(permutation_pvalue(obs[k], n["statistics"][:, k], two_sided=two_sided), self.kept.stats["p"][k])
        for k, p in enumerate(self.kept.relations["p_w"]):
            self.assertEqual(permutation_pvalue(self.kept.relations["w_diff"][k], n["relations"][:, k]), p)

    def test_without_relation_tests_only_statistics_are_kept(self):
        r = sn.compare_groups(self.sheaf, self.data, n_perm=10, seed=0, relation_tests=False, keep_null=True)
        self.assertEqual(set(r.null), {"statistics"})


class TestReportsWithoutMatplotlib(unittest.TestCase):
    def run_code(self, code):
        r = subprocess.run([sys.executable, "-c", BLOCK + code], capture_output=True, text=True, env=ENV, timeout=300)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr[-800:])
        return r.stdout

    def test_comparison_report_and_cli_run(self):
        with tempfile.TemporaryDirectory() as d:
            out = self.run_code(f"""
import warnings; warnings.simplefilter('ignore')
from pathlib import Path
from sheafomics.cli import main
from sheafomics import write_example
cfg = write_example(Path({d!r}), m=30, seed=0)
main(['run', str(cfg)])
reports = list(Path({d!r}).rglob('summary.md'))
assert reports, 'no summary.md'
text = reports[0].read_text()
assert 'Figure not drawn' in text and '![summary]' not in text, text[-400:]
assert not list(Path({d!r}).rglob('figure.png'))
assert list(Path({d!r}).rglob('relations.csv')) and list(Path({d!r}).rglob('run.json'))
print('ok')
""")
            self.assertIn("ok", out)

    def test_scan_and_module_reports(self):
        with tempfile.TemporaryDirectory() as d:
            out = self.run_code(f"""
import warnings; warnings.simplefilter('ignore')
import pandas as pd
import sheafomics as sn
from pathlib import Path
from sheafomics.report import write_scan_report, write_module_report
mod = sn.simulate_module_study(m=40, seed=1)
g = pd.Series(['A'] * 20 + ['B'] * 20, index=mod.X.index)
sc = sn.compare_scans(mod.X, g, n_perm=5, seed=0)
write_scan_report(sc, Path({d!r}) / 'scan')
lab = sn.detect_modules(mod.X); eig = sn.module_eigengenes(mod.X, lab)
write_module_report(lab, eig, sn.module_membership(mod.X, lab, eig), sn.module_trait(eig, mod.traits), Path({d!r}) / 'mod')
for sub, md in (('scan', 'scan_summary.md'), ('mod', 'modules_summary.md')):
    assert 'Figure not drawn' in (Path({d!r}) / sub / md).read_text(), sub
assert not list(Path({d!r}).rglob('*.png'))
print('ok')
""")
            self.assertIn("ok", out)


if __name__ == "__main__":
    unittest.main()
