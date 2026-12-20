"""Figure families of sheafomics.viz (relations, data overview, multi-group, modules, WGCNA baseline, Hodge)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from _viz_fixtures import apoptosis

import sheafomics as sn
import sheafomics.viz as viz

needs_mpl = unittest.skipUnless(viz.has_matplotlib(), "matplotlib not installed")
needs_plotly = unittest.skipUnless(viz.has_plotly(), "plotly not installed")


def close(*figs):
    for f in figs:
        viz.close_figure(f)


class TestRelations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.data, cls.sheaf, cls.res = apoptosis()
        cls.rel = cls.res.relations

    def test_rank_relations_orders_and_filters(self):
        for by in ("E_diff", "w_diff"):
            t = viz.rank_relations(self.res, by=by)
            self.assertEqual(len(t), len(self.rel))
            self.assertTrue((t[by].abs().diff().dropna() <= 1e-12).all())
        t = viz.rank_relations(self.res, by="q_w")
        self.assertTrue(t["q_w"].is_monotonic_increasing)
        self.assertEqual(len(viz.rank_relations(self.res, top=3)), 3)
        self.assertEqual(len(viz.rank_relations(self.res, q=1.1)), len(self.rel))
        self.assertEqual(len(viz.rank_relations(self.res, q=0.0)), 0)
        conflict = ~(self.rel["sign_ok_ref"] & self.rel["sign_ok_other"])
        got = viz.rank_relations(self.res).set_index("label")["sign_conflict"]
        self.assertEqual(int(got.sum()), int(conflict.sum()))
        with self.assertRaises(ValueError):
            viz.rank_relations(self.res, by="nope")

    def test_inputs_are_validated(self):
        with self.assertRaises(ValueError):
            viz.rank_relations(object())
        res0 = sn.compare_groups(self.sheaf, self.data, n_perm=10, seed=0, relation_tests=False)
        with self.assertRaises(ValueError):
            viz.plot_relation_volcano(res0, backend="matplotlib")
        with self.assertRaises(ValueError):
            viz.plot_relation_volcano(self.res, y="z", backend="matplotlib")
        with self.assertRaises(ValueError):
            viz.rank_relations(res0, q=0.05)

    @needs_plotly
    def test_plotly_volcano_and_scatter_contain_every_relation(self):
        n = len(self.rel)
        for q, expect_sig in ((1.1, True), (0.0, False)):
            fig = viz.plot_relation_volcano(self.res, q=q, backend="plotly")
            pts = [t for t in fig.data if t.mode == "markers"]
            self.assertEqual(sum(len(t.x) for t in pts), n)
            ns = [t for t in pts if t.name.startswith("not significant")][0]
            self.assertEqual(len(ns.x) == 0, expect_sig)
        fig = viz.plot_weight_scatter(self.res, backend="plotly")
        pts = [t for t in fig.data if t.mode == "markers"]
        self.assertEqual(sum(len(t.x) for t in pts), n)
        hollow = [t for t in pts if "sign conflict" in t.name]
        self.assertEqual(sum(len(t.x) for t in hollow), int((~(self.rel["sign_ok_ref"] & self.rel["sign_ok_other"])).sum()))

    @needs_mpl
    def test_matplotlib_figures_and_saving(self):
        with tempfile.TemporaryDirectory() as d:
            figs = [viz.plot_relation_volcano(self.res, backend="matplotlib", save=str(Path(d) / "v.png")),
                    viz.plot_weight_scatter(self.res, backend="matplotlib", save=str(Path(d) / "s.png")),
                    viz.plot_relation_ranking(self.res, by="w_diff", save=str(Path(d) / "r.png"))]
            for f in "vsr":
                self.assertGreater((Path(d) / f"{f}.png").stat().st_size, 3_000)
            close(*figs)

    @needs_mpl
    def test_scatter_works_without_relation_tests(self):
        res0 = sn.compare_groups(self.sheaf, self.data, n_perm=10, seed=0, relation_tests=False)
        close(viz.plot_weight_scatter(res0, backend="matplotlib"), viz.plot_relation_ranking(res0))

    @needs_plotly
    def test_plotly_html(self):
        with tempfile.TemporaryDirectory() as d:
            viz.plot_relation_volcano(self.res, backend="plotly", save=str(Path(d) / "v.html"))
            self.assertGreater((Path(d) / "v.html").stat().st_size, 10_000)


class TestDataOverview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.data, cls.sheaf, cls.res = apoptosis()

    def test_tables(self):
        o = viz.compute_data_overview(self.data, self.sheaf)
        pd.testing.assert_series_equal(o.group_sizes, self.data.groups.value_counts().sort_index(), check_names=False)
        self.assertEqual(o.labels, ("Normal", "Disease"))
        self.assertTrue(o.spread_signed)
        coords = set(self.data.X.columns)
        for g in o.missing.index:
            for l in o.missing.columns:
                self.assertEqual(np.isnan(o.missing.loc[g, l]), (g, l) not in coords)
        self.assertEqual(o.notes, sn.diagnose(self.data, self.sheaf))

    def test_missing_and_spread_are_measured(self):
        base = viz.compute_data_overview(self.data)
        X = self.data.X.copy()
        col = X.columns[0]
        X.loc[X.index[:5], col] = np.nan
        X.loc[self.data.groups.to_numpy() == "Disease", col] *= 2.0              # doubles the spread of one group
        o = viz.compute_data_overview(sn.Dataset(X, self.data.groups))
        g, l = col
        self.assertAlmostEqual(o.missing.loc[g, l], 5 / len(X))
        self.assertGreater(o.spread.loc[g, l] - base.spread.loc[g, l], 0.9)       # about +1 on the log2 scale
        self.assertEqual(o.labels, ("Normal", "Disease"))
        self.assertEqual(viz.compute_data_overview(self.data, reference="Disease").labels, ("Disease", "Normal"))

    def test_three_groups_use_the_unsigned_spread(self):
        d = sn.Dataset(self.data.X, pd.Series(np.arange(len(self.data.X)) % 3, index=self.data.X.index))
        o = viz.compute_data_overview(d)
        self.assertFalse(o.spread_signed)
        self.assertTrue((o.spread.to_numpy()[np.isfinite(o.spread.to_numpy())] >= 0).all())

    @needs_mpl
    def test_figure(self):
        fig = viz.plot_data_overview(self.data, self.sheaf)
        self.assertGreaterEqual(len(fig.axes), 4)
        close(fig)
        close(viz.plot_data_overview(viz.compute_data_overview(sn.Dataset(self.data.X))))        # no group labels


class TestMultigroup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        st = sn.simulate_apoptosis_subtypes(m=45, seed=1)
        cls.data, _ = st.data.standardise()
        cls.res = sn.compare_multi(st.sheaf(), cls.data, n_perm=10, seed=0)

    def test_distance_matrix(self):
        M = viz.multigroup_distance_matrix(self.res)
        np.testing.assert_allclose(M.to_numpy(), M.to_numpy().T)
        self.assertTrue((np.diag(M.to_numpy()) == 0).all())
        for r in self.res.pairs.itertuples(index=False):
            self.assertAlmostEqual(M.loc[r.group_a, r.group_b], r.frobenius)
        self.assertEqual(list(M.index), [str(g) for g in self.res.groups])

    @needs_mpl
    def test_figure(self):
        with tempfile.TemporaryDirectory() as d:
            fig = viz.plot_multigroup(self.res, top=5, save=str(Path(d) / "m.png"))
            self.assertGreater((Path(d) / "m.png").stat().st_size, 3_000)
            close(fig)


class TestModules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ms = sn.simulate_module_study(m=70, seed=1)
        cls.labels = sn.detect_modules(cls.ms.X)
        cls.eig = sn.module_eigengenes(cls.ms.X, cls.labels)
        cls.mt = sn.module_trait(cls.eig, cls.ms.traits)

    @needs_mpl
    def test_panels_follow_the_inputs(self):
        only = viz.plot_modules(self.labels)
        self.assertEqual(len(only.axes), 1)
        both = viz.plot_modules(self.labels, self.eig, groups=self.ms.groups)
        self.assertEqual(len(both.axes), 2)
        full = viz.plot_modules(self.labels, self.eig, groups=self.ms.groups, traits=self.ms.traits)
        ready = viz.plot_modules(self.labels, self.eig, groups=self.ms.groups, module_trait_table=self.mt)
        self.assertEqual(len(full.axes), 4)
        self.assertEqual(len(ready.axes), len(full.axes))
        close(only, both, full, ready)

    @needs_mpl
    def test_trait_only(self):
        close(viz.plot_modules(self.labels, self.eig, traits=self.ms.traits))


@needs_mpl
class TestWgcna(unittest.TestCase):
    def test_figure(self):
        ms = sn.simulate_module_study(m=60, seed=2)
        g = pd.Series(["A"] * 30 + ["B"] * 30, index=ms.X.index)
        w = sn.compare_wgcna(ms.X, g, n_perm=10, seed=0)
        fig = viz.plot_wgcna_comparison(w)
        text = " ".join(t.get_text() for ax in fig.axes for t in ax.texts)
        self.assertIn(f"power {w.power:g}", text)
        self.assertIn("mean connectivity", text)
        close(fig)


class TestHodge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        W = np.abs(rng.normal(size=(10, 10)))
        W = (W + W.T) / 2
        np.fill_diagonal(W, 0)
        cls.cx = sn.clique_complex(W, 0.7)
        cls.flow = rng.normal(size=cls.cx.n_edges)

    def test_table_parts_add_up_to_the_flow(self):
        t = viz.hodge_table(self.cx, self.flow)
        np.testing.assert_allclose(t["gradient"] + t["curl"] + t["harmonic"], t["flow"], atol=1e-8)
        self.assertEqual(len(t), self.cx.n_edges)
        named = viz.hodge_table(self.cx, self.flow, labels=[f"g{i}" for i in range(self.cx.n)])
        self.assertTrue(str(named["i"].iloc[0]).startswith("g"))

    @needs_mpl
    def test_figure_uses_the_core_decomposition(self):
        dec = sn.hodge_decompose(self.cx, self.flow)
        fig = viz.plot_hodge(self.cx, self.flow, decomposition=dec)
        self.assertGreaterEqual(len(fig.axes), 5)
        bars = [p.get_height() for p in fig.axes[0].patches]
        np.testing.assert_allclose(bars, [dec["fractions"][k] for k in dec["fractions"]])
        close(fig)


if __name__ == "__main__":
    unittest.main()
