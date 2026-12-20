"""Interactive (Plotly) versions of the energy / spectral figures and the sheaf design diagram."""
import unittest

import numpy as np

from _viz_fixtures import apoptosis, rotation

import sheafomics.viz as viz
from sheafomics.viz._adapters import row_endpoints

needs_mpl = unittest.skipUnless(viz.has_matplotlib(), "matplotlib not installed")
needs_plotly = unittest.skipUnless(viz.has_plotly(), "plotly not installed")


class TestInteractiveBackends(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, data, sheaf, res = apoptosis()
        cls.te = viz.compute_energy_tables(sheaf, data, res)
        cls.ts = viz.compute_spectral_tables(sheaf, data, res)

    @needs_plotly
    def test_energy_heatmaps_carry_the_table_values(self):
        fig = viz.plot_gene_layer_energy(self.te, backend="plotly")
        genes = list(self.te.gene_ranking.index[:30])
        for trace, table in zip(fig.data, (self.te.gene_layer[self.te.reference], self.te.gene_layer[self.te.other],
                                           self.te.gene_layer_diff)):
            np.testing.assert_allclose(np.array(trace.z, float), table.loc[genes].to_numpy(float), equal_nan=True)
            self.assertEqual(list(trace.y), genes)

    @needs_plotly
    def test_gene_ranking_matches_the_table(self):
        fig = viz.plot_gene_ranking(self.te, top=5, backend="plotly")
        np.testing.assert_allclose(np.array(fig.data[0].x, float), self.te.gene_ranking["diff"].head(5).iloc[::-1])

    @needs_plotly
    def test_spectra_match_the_table(self):
        fig = viz.plot_spectra(self.ts, backend="plotly")
        lines = [t for t in fig.data if t.type == "scatter" and t.mode == "lines" and t.showlegend is not False]
        for tr, g in zip(lines, (self.ts.reference, self.ts.other)):
            np.testing.assert_allclose(np.array(tr.y, float), self.ts.eigenvalues[g])

    @needs_mpl
    def test_default_is_still_matplotlib(self):
        for fig in (viz.plot_gene_layer_energy(self.te), viz.plot_gene_ranking(self.te), viz.plot_spectra(self.ts)):
            self.assertEqual(viz._common.figure_kind(fig), "matplotlib")
            viz.close_figure(fig)

    def test_unknown_backend(self):
        with self.assertRaises(ValueError):
            viz.plot_spectra(self.ts, backend="bokeh")


class TestSheafDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.sheaf, _ = apoptosis()
        _, _, cls.ms, _ = rotation()

    def test_table_describes_every_relation_row(self):
        t = viz.sheaf_design_table(self.sheaf)
        self.assertEqual(len(t), len(self.sheaf.relations))
        self.assertEqual(int((t["prior_sign"] < 0).sum()), int((np.asarray(self.sheaf.signs) < 0).sum()))
        self.assertEqual(set(t["kind"]), {"within", "between"})
        self.assertEqual(list(t["a"]), [a for a, _ in row_endpoints(self.sheaf)])
        tm = viz.sheaf_design_table(self.ms)
        self.assertEqual(len(tm), self.ms.n_rows)

    @needs_plotly
    def test_plotly_has_one_node_trace_per_layer_and_dashed_negative_edges(self):
        fig = viz.plot_sheaf_design(self.sheaf, backend="plotly")
        layers = list(dict.fromkeys(l for _, l in self.sheaf.coords))
        names = [t.name for t in fig.data if t.mode == "markers" and t.showlegend is not False]
        self.assertEqual(names, [str(l) for l in layers])
        dashed = [t for t in fig.data if t.mode == "lines" and t.line.dash == "dash"]
        self.assertTrue(dashed and all("negative" in t.name for t in dashed))

    @needs_plotly
    def test_map_sheaf_and_saving(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            viz.plot_sheaf_design(self.ms, backend="plotly", save=str(Path(d) / "d.html"))
            self.assertGreater((Path(d) / "d.html").stat().st_size, 10_000)

    @needs_mpl
    def test_matplotlib_scalar_and_map_sheaf(self):
        genes = list(dict.fromkeys(g for g, _ in self.sheaf.coords))
        pos = {g: (float(i), float(i % 2)) for i, g in enumerate(genes)}
        for sh, kw in ((self.sheaf, {"positions": pos}), (self.ms, {})):
            fig = viz.plot_sheaf_design(sh, backend="matplotlib", **kw)
            self.assertEqual(len(fig.axes), 1)
            viz.close_figure(fig)


if __name__ == "__main__":
    unittest.main()


class TestPermutationNull(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import sheafomics as sn
        _, cls.data, cls.sheaf, cls.base = apoptosis(m=40, seed=1, n_perm=30)
        cls.res = sn.compare_groups(cls.sheaf, cls.data, reference="Normal", n_perm=30, seed=0, keep_null=True)

    def test_table_rederives_every_reported_p_value(self):
        t = viz.permutation_null_table(self.res)
        self.assertEqual(len(t), 3)
        np.testing.assert_array_equal(t["p"], t["p_recomputed"])
        np.testing.assert_allclose(t["observed"], self.res.stats["difference (other - reference)"])
        self.assertTrue((t["null_lo"] <= t["null_hi"]).all() and (t["n_perm"] == 30).all())

    def test_a_result_without_nulls_is_explained(self):
        with self.assertRaises(ValueError) as cm:
            viz.permutation_null_table(self.base)
        self.assertIn("keep_null=True", str(cm.exception))

    @needs_mpl
    def test_figure_panels(self):
        fig = viz.plot_permutation_null(self.res)
        self.assertEqual(len(fig.axes), 3)
        viz.close_figure(fig)
        label = self.res.relations["label"].iloc[0]
        fig = viz.plot_permutation_null(self.res, relations=[label, 1], top=2)
        self.assertEqual(sum(a.axison for a in fig.axes), 7)            # 3 statistics + 2 chosen + 2 best
        viz.close_figure(fig)
        with self.assertRaises(ValueError):
            viz.plot_permutation_null(self.res, relations="no such relation")

    @needs_mpl
    def test_relation_panels_need_relation_nulls(self):
        import sheafomics as sn
        r = sn.compare_groups(self.sheaf, self.data, n_perm=10, seed=0, relation_tests=False, keep_null=True)
        close = viz.close_figure
        close(viz.plot_permutation_null(r))
        with self.assertRaises(ValueError):
            viz.plot_permutation_null(r, top=1)

    @needs_mpl
    def test_report_gets_the_null_figure_only_when_nulls_exist(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            rep = viz.write_viz_report(d, self.res, self.sheaf, self.data, interactive=False, sections=("null",))
            self.assertIn("permutation null", rep.figures)
            rep = viz.write_viz_report(d, self.base, self.sheaf, self.data, interactive=False, sections=("null",))
            self.assertEqual(rep.figures, {})


def _legends(axes):
    from matplotlib.legend import Legend
    return [c for a in axes for c in a.get_children() if isinstance(c, Legend)]


@needs_mpl
class TestNetworkLayout(unittest.TestCase):
    """The static network has no x/y axis or axis names, and its key (legend, colour bar, notes) never overlaps the network."""

    @classmethod
    def setUpClass(cls):
        _, _, cls.sheaf, cls.res = apoptosis()

    def test_no_axes_and_a_separate_readable_key(self):
        fig = viz.plot_multilayer_network(self.sheaf, self.res, backend="matplotlib", q_max=0.05, highlight="BAX")
        net, side = fig.axes[0], fig.axes[1:4]
        for ax in (net, *side):
            self.assertFalse(ax.axison)
        self.assertEqual((net.get_xlabel(), net.get_ylabel()), ("", ""))
        fig.canvas.draw()
        box = net.get_window_extent()
        legends = _legends(side)
        self.assertTrue(legends)
        layers = {t.get_text() for lg in legends for t in lg.get_texts()}
        self.assertTrue({l for _, l in self.sheaf.coords} <= layers)
        for lg in legends:
            self.assertFalse(lg.get_window_extent().overlaps(box), "legend overlaps the network")
        text = " ".join(t.get_text() for a in fig.axes for t in a.texts)
        colour_bar = [c for a in fig.axes for c in a.child_axes]                  # inset axes holding the colour bar
        self.assertEqual(len(colour_bar), 1)
        self.assertIn("weight change", colour_bar[0].get_xlabel())
        self.assertFalse(colour_bar[0].get_window_extent().overlaps(box), "colour bar overlaps the network")
        self.assertIn("dimmed line: not a relation of BAX", text)
        viz.close_figure(fig)

    def test_colours_are_the_layer_palette(self):
        fig = viz.plot_multilayer_network(self.sheaf, self.res, backend="matplotlib")
        handles = [h for lg in _legends(fig.axes[1:4]) for h in getattr(lg, "legend_handles", None) or lg.legendHandles
                   if h.get_marker() == "o"]
        got = [h.get_color() for h in handles]
        self.assertEqual(got, viz.LAYER_COLORS[:len(got)])
        viz.close_figure(fig)
