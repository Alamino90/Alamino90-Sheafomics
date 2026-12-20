"""sheafomics.viz architecture: the core stays frozen and independent, Matplotlib/Plotly stay optional.

None of these tests needs Matplotlib or Plotly.
"""
import ast
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
PKG = SRC / "sheafomics"
VIZ = PKG / "viz"
ENV = {**os.environ, "PYTHONPATH": str(SRC)}


def run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=ENV, timeout=300)


BLOCK = "import sys\nfor _n in ('matplotlib', 'plotly'):\n    sys.modules[_n] = None\n"      # makes `import matplotlib` fail


class TestCoreIsFrozen(unittest.TestCase):
    """Every core module matches the SHA-256 manifest tests/core_manifest.json, so a change to the core is always deliberate.

    After an intended core edit: regenerate the manifest (``python tests/_golden.py manifest tests/core_manifest.json``), keep
    ``test_core_regression.py`` passing (or explain the changed numbers) and add a CHANGELOG entry (see CONTRIBUTING.md).
    """

    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((HERE / "core_manifest.json").read_text())["files"]

    def test_core_modules_match_the_manifest(self):
        changed = [n for n, d in self.manifest.items() if hashlib.sha256((PKG / n).read_bytes()).hexdigest() != d]
        self.assertEqual(changed, [], f"core modules changed: {changed}")

    def test_the_numerical_modules_are_covered_by_the_manifest(self):
        for name in ("sheaf.py", "cohomology.py", "scan.py", "maps.py", "topology.py", "baselines.py", "multi.py", "modules.py",
                     "mapsheaf.py", "graph.py", "data.py", "compare.py"):
            self.assertIn(name, self.manifest, name)

    def test_no_new_or_removed_core_modules(self):
        now = {p.name for p in PKG.glob("*.py")}
        self.assertEqual(now, set(self.manifest), "core module set changed")

    def test_core_init_does_not_mention_viz(self):
        text = (PKG / "__init__.py").read_text()
        self.assertEqual([l for l in text.splitlines() if "viz" in l.lower()], [], "core __init__ mentions viz")


class TestDependencyDirection(unittest.TestCase):
    """core -> viz imports are forbidden; viz -> core imports are the integration."""

    def test_core_never_imports_viz(self):
        offenders = []
        for p in PKG.glob("*.py"):
            for node in ast.walk(ast.parse(p.read_text())):
                mods = []
                if isinstance(node, ast.ImportFrom):
                    mods = [("." * node.level) + (node.module or "")] + [a.name for a in node.names]
                elif isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                if any(m.split(".")[-1] == "viz" or ".viz" in m for m in mods):
                    offenders.append(p.name)
        self.assertEqual(offenders, [])

    def test_only_the_adapter_reads_private_core_attributes(self):
        private = re.compile(r"\.(_within|_edges)\b")
        offenders = [p.name for p in VIZ.glob("*.py") if p.name != "_adapters.py" and private.search(p.read_text())]
        self.assertEqual(offenders, [], "private core attributes must be accessed in viz/_adapters.py only")

    def test_viz_modules_import_plotting_libraries_lazily(self):
        top_level = []
        for p in VIZ.glob("*.py"):
            if p.name == "_mpl.py":                       # imported only from inside drawing functions
                continue
            for node in ast.parse(p.read_text()).body:    # module level only
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                    [node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else []
                if any(n.split(".")[0] in ("matplotlib", "plotly") for n in names):
                    top_level.append(p.name)
        self.assertEqual(top_level, [])

    def test_viz_sources_parse_as_python_3_9(self):
        for p in VIZ.glob("*.py"):
            ast.parse(p.read_text(), filename=str(p), feature_version=(3, 9))


class TestOptionalDependencies(unittest.TestCase):
    def test_import_loads_neither_library(self):
        r = run("import sys, sheafomics, sheafomics.viz\n"
                "assert 'matplotlib' not in sys.modules and 'plotly' not in sys.modules, sorted(sys.modules)\nprint('ok')")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ok", r.stdout)

    def test_everything_numerical_works_without_the_libraries(self):
        r = run(BLOCK + """
import warnings; warnings.simplefilter('ignore')
import numpy as np, pandas as pd
from sheafomics import compare_groups, simulate_apoptosis
import sheafomics.viz as viz
assert viz.available_backends() == ()
study = simulate_apoptosis(m=40, seed=1); data, _ = study.data.standardise(); sheaf = study.sheaf()
res = compare_groups(sheaf, data, n_perm=10, seed=0)
net = viz.build_multilayer_network(sheaf, res)
tabs = viz.compute_energy_tables(sheaf, data, res)
spec = viz.compute_spectral_tables(sheaf, data, res)
rng = np.random.default_rng(0)
X = pd.DataFrame(rng.normal(size=(40, 12)), columns=[f'g{i}' for i in range(12)])
boot = viz.bootstrap_scan(X, ['a'] * 20 + ['b'] * 20, densities=[0.1, 0.3], n_boot=20, metrics=('gap',))
print('ok', len(net.edges), len(tabs.gene_ranking), len(spec.coords), len(boot.top_densities))
""")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(r.stdout.startswith("ok"), r.stdout)

    def test_drawing_without_the_libraries_gives_an_actionable_error(self):
        r = run(BLOCK + """
import warnings; warnings.simplefilter('ignore')
from sheafomics import compare_groups, simulate_apoptosis
import sheafomics.viz as viz
study = simulate_apoptosis(m=40, seed=1); data, _ = study.data.standardise(); sheaf = study.sheaf()
res = compare_groups(sheaf, data, n_perm=10, seed=0)
t = viz.compute_energy_tables(sheaf, data, res)
for call in (lambda: viz.plot_multilayer_network(sheaf, res),
             lambda: viz.plot_multilayer_network(sheaf, res, backend='plotly'),
             lambda: viz.plot_multilayer_network(sheaf, res, backend='matplotlib'),
             lambda: viz.plot_gene_ranking(t)):
    try:
        call()
    except viz.MissingDependencyError as exc:
        assert isinstance(exc, ImportError) and 'pip install' in str(exc), str(exc)
    else:
        raise SystemExit('no error raised')
print('ok')
""")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib not installed")
    def test_plotly_missing_but_matplotlib_present_falls_back(self):
        r = run("import sys\nsys.modules['plotly'] = None\n" + """
import warnings; warnings.simplefilter('ignore')
import matplotlib; matplotlib.use('Agg')
from sheafomics import compare_groups, simulate_apoptosis
import sheafomics.viz as viz
study = simulate_apoptosis(m=40, seed=1); data, _ = study.data.standardise(); sheaf = study.sheaf()
res = compare_groups(sheaf, data, n_perm=10, seed=0)
fig = viz.plot_multilayer_network(sheaf, res)             # backend='auto'
assert type(fig).__module__.startswith('matplotlib'), type(fig)
try:
    viz.plot_multilayer_network(sheaf, res, backend='plotly')
except viz.MissingDependencyError:
    print('ok')
""")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("ok", r.stdout)


class TestBackendResolution(unittest.TestCase):
    def test_resolution_rules(self):
        from sheafomics.viz import _backends as b
        orig = b.available_backends
        try:
            b.available_backends = lambda: ("matplotlib",)
            self.assertEqual(b.resolve_backend("auto"), "matplotlib")
            self.assertEqual(b.resolve_backend("auto", ("plotly", "matplotlib")), "matplotlib")
            with self.assertRaises(b.MissingDependencyError):
                b.resolve_backend("plotly")
            with self.assertRaises(ValueError):
                b.resolve_backend("bokeh")
            with self.assertRaises(ValueError):
                b.resolve_backend("plotly", supports=("matplotlib",))
            b.available_backends = lambda: ()
            with self.assertRaises(b.MissingDependencyError) as cm:
                b.resolve_backend("auto")
            self.assertIn("pip install", str(cm.exception))
            b.available_backends = lambda: ("plotly", "matplotlib")
            self.assertEqual(b.resolve_backend("auto"), "plotly")
            self.assertEqual(b.resolve_backend("auto", ("matplotlib", "plotly")), "matplotlib")
        finally:
            b.available_backends = orig

    def test_public_api_is_complete(self):
        import sheafomics.viz as viz
        missing = [n for n in viz.__all__ if not hasattr(viz, n)]
        self.assertEqual(missing, [])
        self.assertEqual(viz.__version__, __import__("sheafomics").__version__)


if __name__ == "__main__":
    unittest.main()
