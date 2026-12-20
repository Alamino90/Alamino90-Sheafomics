"""Batch report, command-line entry point and the example script of sheafomics.viz."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from _viz_fixtures import apoptosis, rotation

import sheafomics.viz as viz

ROOT = Path(__file__).resolve().parent.parent
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "MPLBACKEND": "Agg"}
needs_mpl = unittest.skipUnless(viz.has_matplotlib(), "matplotlib not installed")


@needs_mpl
class TestReport(unittest.TestCase):
    def test_every_family_is_written_and_indexed(self):
        _, data, sheaf, res = apoptosis()
        with tempfile.TemporaryDirectory() as d:
            rep = viz.write_viz_report(d, res, sheaf, data, interactive=False)
            self.assertEqual(rep.skipped, {})
            self.assertEqual(len(rep.figures), 14)
            for f in rep.figures.values():
                self.assertGreater((Path(d) / f).stat().st_size, 2_000, f)
            index = rep.index.read_text()
            for f in rep.figures.values():
                self.assertIn(f, index)

    @unittest.skipUnless(viz.has_plotly(), "plotly not installed")
    def test_interactive_pages_are_html(self):
        _, data, sheaf, res = apoptosis()
        with tempfile.TemporaryDirectory() as d:
            rep = viz.write_viz_report(d, res, sheaf, data, sections=("relations", "network"))
            self.assertTrue(rep.figures["multi-layer network"].endswith(".html"))
            self.assertTrue(rep.figures["relation volcano"].endswith(".html"))
            rep = viz.write_viz_report(d, res, sheaf, data, sections=("design", "energy", "spectral"))
            self.assertTrue(rep.figures["sheaf design"].endswith(".html"))
            for k in ("gene x layer energy (interactive)", "gene ranking (interactive)", "spectra (interactive)"):
                self.assertIn(k, rep.figures)
            self.assertEqual(rep.skipped, {})

    def test_map_sheaf_gets_the_restriction_figure(self):
        _, data, ms, res = rotation()
        with tempfile.TemporaryDirectory() as d:
            rep = viz.write_viz_report(d, res, ms, data, interactive=False, sections=("restriction", "network"))
            self.assertIn("restriction maps", rep.figures)
            self.assertEqual(rep.skipped, {})

    def test_a_failing_family_does_not_stop_the_others(self):
        _, data, sheaf, res = apoptosis()
        with tempfile.TemporaryDirectory() as d:
            with self.assertWarns(UserWarning):
                rep = viz.write_viz_report(d, res, sheaf, data, interactive=False, sections=("spectral", "relations"),
                                           max_coords=3)
            self.assertIn("spectral", rep.skipped)
            self.assertIn("relation ranking", rep.figures)

    def test_unknown_section(self):
        _, data, sheaf, res = apoptosis()
        with self.assertRaises(ValueError):
            viz.write_viz_report(tempfile.gettempdir(), res, sheaf, data, sections=("nope",))


class TestEntryPointAndExample(unittest.TestCase):
    def run_py(self, *args):
        return subprocess.run([sys.executable, *args], capture_output=True, text=True, env=ENV, timeout=300)

    def test_check_command(self):
        r = self.run_py("-m", "sheafomics.viz", "check")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("sheafomics.viz", r.stdout)

    @needs_mpl
    def test_demo_command(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_py("-m", "sheafomics.viz", "demo", d, "--samples", "40", "--perm", "20")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((Path(d) / "index.html").exists())
            self.assertIn("wrote", r.stdout)

    @needs_mpl
    def test_report_command_on_a_config(self):
        from sheafomics import write_example
        with tempfile.TemporaryDirectory() as d:
            cfg = write_example(Path(d), m=30, seed=0)
            r = self.run_py("-m", "sheafomics.viz", "report", str(cfg), str(Path(d) / "figs"))
            self.assertEqual(r.returncode, 0, r.stderr[-600:])
            self.assertTrue((Path(d) / "figs" / "permutation_null.png").exists())
            self.assertTrue((Path(d) / "figs" / "index.html").exists())
            r = self.run_py("-m", "sheafomics.viz", "report", str(cfg), str(Path(d) / "figs2"), "--no-null")
            self.assertEqual(r.returncode, 0, r.stderr[-600:])
            self.assertFalse((Path(d) / "figs2" / "permutation_null.png").exists())

    def test_example_script_runs(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_py(str(ROOT / "examples" / "viz_demo.py"), str(Path(d) / "out"))
            self.assertEqual(r.returncode, 0, r.stderr[-500:])
            self.assertIn("figures written", r.stdout)


if __name__ == "__main__":
    unittest.main()
