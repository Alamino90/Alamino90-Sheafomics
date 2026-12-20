"""The tutorial package (tutorials/): six executed notebooks, example scripts and data stay consistent with sheafomics."""
import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import sheafomics
import sheafomics.io
import sheafomics.viz as viz

ROOT = Path(__file__).resolve().parent.parent
TUT = ROOT / "tutorials"
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "MPLBACKEND": "Agg"}
NOTEBOOKS = sorted((TUT / "notebooks").glob("*.ipynb"))
SOURCES = sorted((TUT / "tools" / "nb_src").glob("*.py"))
needs_mpl = unittest.skipUnless(viz.has_matplotlib(), "matplotlib not installed")


def load_builder():
    spec = importlib.util.spec_from_file_location("build_notebooks", TUT / "tools" / "build_notebooks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestPackageLayout(unittest.TestCase):
    def test_six_notebooks_with_sources(self):
        self.assertEqual([p.name[:2] for p in NOTEBOOKS], ["01", "02", "03", "04", "05", "06"])
        self.assertEqual([p.stem for p in NOTEBOOKS], [p.stem for p in SOURCES])

    def test_data_examples_and_docs_exist(self):
        for d in ("apoptosis_demo", "raw_messy", "subtypes_demo", "module_demo", "rotation_demo", "real_dataset"):
            self.assertTrue((TUT / "data" / d).is_dir(), d)
        for f in ("basic_example.py", "statistical_example.py", "visualization_example.py"):
            self.assertTrue((TUT / "examples" / f).exists(), f)
        for f in ("README.md", "PROJECT_MEMORY.md", "requirements.txt"):
            self.assertTrue((TUT / f).exists(), f)
        self.assertIn(sheafomics.__version__, (TUT / "README.md").read_text())

    def test_notebooks_are_valid_nbformat_4_and_executed(self):
        for p in NOTEBOOKS:
            nb = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4, p.name)
            code = [c for c in nb["cells"] if c["cell_type"] == "code"]
            self.assertTrue(code, p.name)
            self.assertTrue(all(c["execution_count"] is not None for c in code), f"{p.name} was not executed")

    def test_notebook_05_shows_the_figures_including_the_third_network_view(self):
        nb = json.loads((TUT / "notebooks" / "05_visualization.ipynb").read_text(encoding="utf-8"))
        images = sum("image/png" in o.get("data", {}) for c in nb["cells"] if c["cell_type"] == "code" for o in c["outputs"])
        self.assertGreaterEqual(images, 14)
        src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        self.assertIn('plot_multilayer_network(sheaf, result, backend="matplotlib", q_max=0.05)', src)
        self.assertIn("highlight=top_gene", src)
        self.assertTrue((TUT / "outputs" / "05_figures" / "network_focus.png").exists())


class TestNotebooksMatchTheirSources(unittest.TestCase):
    def test_notebook_cells_equal_the_percent_sources(self):
        builder = load_builder()
        for src in SOURCES:
            cells = builder.parse_percent(src.read_text(encoding="utf-8"))
            nb = json.loads((TUT / "notebooks" / f"{src.stem}.ipynb").read_text(encoding="utf-8"))
            self.assertEqual([c["cell_type"] for c in cells], [c["cell_type"] for c in nb["cells"]], src.name)
            for a, b in zip(cells, nb["cells"]):
                self.assertEqual(a["source"], "".join(b["source"]), f"{src.name}: rebuild with tools/build_notebooks.py")

    def test_every_code_cell_compiles(self):
        for src in SOURCES:
            for c in load_builder().parse_percent(src.read_text(encoding="utf-8")):
                if c["cell_type"] == "code":
                    lines = [ln for ln in c["source"].splitlines() if not re.match(r"\s*[%!][A-Za-z]", ln)]  # skip magics
                    ast.parse("\n".join(lines))


class TestTutorialsUseOnlyExistingApi(unittest.TestCase):
    """A renamed or removed function would break a tutorial: check every sheafomics name the sources and examples use."""

    def test_imported_names_and_viz_attributes_exist(self):
        missing = []
        for path in SOURCES + sorted((TUT / "examples").glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module in ("sheafomics", "sheafomics.io", "sheafomics.viz"):
                    mod = {"sheafomics": sheafomics, "sheafomics.io": sheafomics.io, "sheafomics.viz": viz}[node.module]
                    missing += [f"{path.name}: {node.module}.{a.name}" for a in node.names if not hasattr(mod, a.name)]
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "viz":
                    if not hasattr(viz, node.attr):
                        missing.append(f"{path.name}: viz.{node.attr}")
        self.assertEqual(missing, [])

    def test_tutorial_docs_name_the_current_version(self):
        for f in ("README.md", "PROJECT_MEMORY.md"):
            text = (TUT / f).read_text()
            self.assertIn("SheafOmics", text, f)
            self.assertIn(sheafomics.__version__, text, f)


class TestExamplesRun(unittest.TestCase):
    def run_example(self, name, *args):
        r = subprocess.run([sys.executable, str(TUT / "examples" / name), *args], capture_output=True, text=True, env=ENV,
                           cwd=TUT, timeout=280)
        self.assertEqual(r.returncode, 0, f"{name}: {r.stderr[-500:]}")
        self.assertGreater(len(r.stdout), 40, name)
        return r.stdout

    def test_basic_and_statistical(self):
        self.run_example("basic_example.py")
        self.run_example("statistical_example.py")

    @needs_mpl
    def test_visualization_example_writes_three_figures_and_the_report(self):
        with tempfile.TemporaryDirectory() as d:
            self.run_example("visualization_example.py", d)
            for f in ("volcano.png", "network.png", "network_focus.png"):
                self.assertGreater((Path(d) / f).stat().st_size, 2_000, f)
            self.assertGreater((Path(d) / "report" / "index.html").stat().st_size, 500)

    def test_apoptosis_demo_config_passes_the_cli_check(self):
        r = subprocess.run([sys.executable, "-m", "sheafomics", "check", "config.json"], capture_output=True, text=True, env=ENV,
                           cwd=TUT / "data" / "apoptosis_demo", timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout[-300:] + r.stderr[-300:])


if __name__ == "__main__":
    unittest.main()
