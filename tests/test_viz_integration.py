"""sheafomics.viz integration: the figures and tables agree with the numbers the core itself reports."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from _viz_fixtures import apoptosis, rotation

import sheafomics.viz as viz
from sheafomics import compare_scans
from sheafomics.scan import full_weights, spectral_scan

HAS_MPL, HAS_PLOTLY = viz.has_matplotlib(), viz.has_plotly()
needs_mpl = unittest.skipUnless(HAS_MPL, "matplotlib not installed")
needs_plotly = unittest.skipUnless(HAS_PLOTLY, "plotly not installed")


def close(*figs):
    for f in figs:
        viz.close_figure(f)


class TestNetwork(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.data, cls.sheaf, cls.res = apoptosis()

    def test_tables_follow_the_comparison_result(self):
        net = viz.build_multilayer_network(self.sheaf, self.res)
        rel = self.res.relations
        self.assertEqual(len(net.edges), len(rel))
        np.testing.assert_allclose(net.edges["w_diff"], rel["w_diff"])
        np.testing.assert_allclose(net.edges["w_ref"], rel["w_ref"])
        self.assertEqual(len(net.nodes), len(self.sheaf.coords))                  # one node per (gene, layer)
        self.assertEqual(net.labels, (self.res.reference, self.res.other))
        self.assertTrue(net.nodes["size"].between(9, 33).all())
        self.assertTrue(net.edges["width"].between(0.8, 7.0).all())
        for c in ("x0", "y0", "x1", "y1", "color", "dashed", "faded"):
            self.assertIn(c, net.edges)

    def test_dashed_edges_are_the_sign_conflicts(self):
        rel = self.res.relations
        net = viz.build_multilayer_network(self.sheaf, self.res, sign_rule="either", sign_min_weight=0.1)
        expect = ((~rel["sign_ok_ref"]) & (rel["w_ref"] >= 0.1)) | ((~rel["sign_ok_other"]) & (rel["w_other"] >= 0.1))
        np.testing.assert_array_equal(net.edges["dashed"].to_numpy(), expect.to_numpy())
        both = viz.build_multilayer_network(self.sheaf, self.res, sign_rule="both")
        self.assertLessEqual(int(both.edges["dashed"].sum()), int(net.edges["dashed"].sum()))

    def test_q_max_fades_non_significant_relations(self):
        none = viz.build_multilayer_network(self.sheaf, self.res, q_max=1.0)
        self.assertFalse(none.edges["faded"].any())
        allf = viz.build_multilayer_network(self.sheaf, self.res, q_max=0.0)
        self.assertTrue(allf.edges["faded"].all())
        mid = viz.build_multilayer_network(self.sheaf, self.res, q_max=0.05)
        np.testing.assert_array_equal(mid.edges["faded"].to_numpy(), (self.res.relations["q_w"] > 0.05).to_numpy())

    def test_size_and_strength_options(self):
        for size_by in ("energy", "energy_diff", "weight"):
            for strength in ("mean", "max", "ref", "other"):
                net = viz.build_multilayer_network(self.sheaf, self.res, size_by=size_by, strength=strength)
                self.assertTrue(np.isfinite(net.nodes["size"]).all())
        with self.assertRaises(ValueError):
            viz.build_multilayer_network(self.sheaf, self.res, size_by="nope")

    def test_wrong_sheaf_is_rejected(self):
        _, _, ms, _ = rotation()
        with self.assertRaises(ValueError):
            viz.build_multilayer_network(ms, self.res)

    def test_custom_positions_are_used(self):
        genes = list(dict.fromkeys(g for g, _ in self.sheaf.coords))
        pos = {g: (float(i), 0.0) for i, g in enumerate(genes)}
        net = viz.build_multilayer_network(self.sheaf, self.res, positions=pos)
        self.assertEqual(net.positions[genes[2]], (2.0, 0.0))

    def test_map_sheaf_gives_one_gene_to_gene_edge_per_map(self):
        study, data, ms, res = rotation()
        net = viz.build_multilayer_network(ms, res)
        self.assertEqual(len(net.edges), len(ms._edges))                 # every matrix map becomes one edge
        self.assertTrue(net.nodes["layer"].isna().any())                 # gene hubs

    @needs_plotly
    def test_plotly_figure_has_gene_dropdown_and_saves_html(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "net.html"
            fig = viz.plot_multilayer_network(self.sheaf, self.res, backend="plotly", save=str(out), q_max=0.05,
                                              highlight="TP53")
            genes = set(g for g, _ in self.sheaf.coords)
            self.assertEqual(len(fig.layout.updatemenus[0].buttons), len(genes) + 1)
            self.assertGreater(out.stat().st_size, 10_000)
            self.assertIn("plotly", out.read_text()[:200000].lower())
        with self.assertRaises(ValueError):
            viz.plot_multilayer_network(self.sheaf, self.res, backend="plotly", highlight="NOT_A_GENE")

    @needs_mpl
    def test_matplotlib_figure_saves_png(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "net.png"
            fig = viz.plot_multilayer_network(self.sheaf, self.res, backend="matplotlib", save=str(out), highlight="BAX")
            self.assertGreater(out.stat().st_size, 5_000)
            close(fig)

    @needs_mpl
    def test_map_sheaf_matplotlib(self):
        _, _, ms, res = rotation()
        close(viz.plot_multilayer_network(ms, res, backend="matplotlib"))


class TestEnergy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.data, cls.sheaf, cls.res = apoptosis()
        cls.t = viz.compute_energy_tables(cls.sheaf, cls.data, cls.res)

    def test_unit_energies_add_up_to_the_cores_patient_energy(self):
        pe = self.res.patient_energy.set_index("sample")["energy"]
        np.testing.assert_allclose(self.t.patient.set_index("sample")["energy"].reindex(pe.index), pe, rtol=1e-9)
        np.testing.assert_allclose(self.t.sample_gene.sum(axis=1).reindex(pe.index), pe, rtol=1e-9)

    def test_group_summary_matches_compare_groups(self):
        self.assertAlmostEqual(self.t.patient_stats["mean_ref"], self.res.patient["mean_ref"], places=9)
        self.assertAlmostEqual(self.t.patient_stats["mean_other"], self.res.patient["mean_other"], places=9)
        self.assertAlmostEqual(self.t.patient_stats["auc"], self.res.patient["auc"], places=9)

    def test_ranking_is_ordered_and_well_formed(self):
        r = self.t.gene_ranking
        self.assertTrue((r["diff"].abs().diff().dropna() <= 1e-12).all())
        self.assertTrue(r["q"].between(0, 1).all() and r["p"].between(0, 1).all())
        self.assertAlmostEqual(float(r["share_of_difference"].abs().sum()), 1.0, places=9)
        self.assertEqual(list(r["rank"]), list(range(1, len(r) + 1)))
        self.assertEqual(set(r.index), set(g for g, _ in self.sheaf.coords))

    def test_gene_layer_tables(self):
        gl = self.t.gene_layer[self.t.reference]
        genes = list(dict.fromkeys(g for g, _ in self.sheaf.coords))
        self.assertEqual(list(gl.index), genes)
        absent = [(g, l) for g in genes for l in gl.columns if (g, l) not in set(self.sheaf.coords)]
        self.assertTrue(all(np.isnan(gl.loc[g, l]) for g, l in absent))
        np.testing.assert_allclose((self.t.gene_layer[self.t.other] - gl).to_numpy(), self.t.gene_layer_diff.to_numpy(),
                                   equal_nan=True)

    def test_without_result_the_defaults_are_the_same(self):
        t2 = viz.compute_energy_tables(self.sheaf, self.data)
        np.testing.assert_allclose(t2.patient["energy"], self.t.patient["energy"])
        t3 = viz.compute_energy_tables(self.sheaf, self.data, reference="Disease")
        self.assertEqual((t3.reference, t3.other), ("Disease", "Normal"))

    def test_map_sheaf_energies_add_up_too(self):
        _, data, ms, res = rotation()
        t = viz.compute_energy_tables(ms, data, res)
        np.testing.assert_allclose(t.patient["energy"].to_numpy(), res.patient_energy["energy"].to_numpy(), rtol=1e-8)
        self.assertIn("(map)", t.gene_layer[t.reference].columns)

    def test_three_groups_are_rejected(self):
        d = self.data.subset(np.ones(self.data.n_samples, bool))
        d.groups = pd.Series(["a", "b", "c"] * (d.n_samples // 3) + ["a"] * (d.n_samples % 3), index=d.X.index)
        with self.assertRaises(ValueError):
            viz.compute_energy_tables(self.sheaf, d)

    @needs_mpl
    def test_report_saves_four_figures(self):
        with tempfile.TemporaryDirectory() as d:
            t, figs = viz.plot_energy_report(self.sheaf, self.data, self.res, save_prefix=str(Path(d) / "e"))
            self.assertEqual(sorted(figs), ["gene_layer", "group", "ranking", "sample_gene"])
            for k in figs:
                self.assertGreater((Path(d) / f"e_{k}.png").stat().st_size, 3_000)
            close(*figs.values())


class TestSpectral(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.data, cls.sheaf, cls.res = apoptosis()
        cls.t = viz.compute_spectral_tables(cls.sheaf, cls.data, cls.res)

    def test_spectra_equal_those_stored_by_compare_groups(self):
        for g in (self.res.reference, self.res.other):
            np.testing.assert_allclose(self.t.eigenvalues[g], self.res.spectra[g], atol=1e-8)

    def test_kernel_and_cohomology_are_consistent(self):
        c = self.t.cohomology
        for g in (self.res.reference, self.res.other):
            s = c[c["group"] == g].sort_values("threshold")
            self.assertEqual(int(s["h0"].iloc[0]), self.t.kernel_dim[g])
            self.assertTrue((np.diff(s["h0"]) >= 0).all(), "removing relations can only enlarge H0")

    def test_sections_are_unit_vectors_in_the_kernel(self):
        for g in (self.res.reference, self.res.other):
            D, w = self.t.deltas[g], self.t.weights[g]
            for _size, v in self.t.sections[g]:
                self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=9)
                self.assertLess(float(np.abs(D[w > 1e-9] @ v).max()), 1e-6)

    def test_eigenvectors_are_orthonormal(self):
        V = self.t.eigenvectors[self.res.reference]
        np.testing.assert_allclose(V.T @ V, np.eye(V.shape[1]), atol=1e-8)

    def test_size_guard_and_map_sheaf(self):
        with self.assertRaises(ValueError):
            viz.compute_spectral_tables(self.sheaf, self.data, self.res, max_coords=3)
        _, data, ms, res = rotation()
        t = viz.compute_spectral_tables(ms, data, res)
        for g in t.eigenvalues:
            np.testing.assert_allclose(t.eigenvalues[g], res.spectra[g], atol=1e-8)

    @needs_mpl
    def test_report_saves_four_figures(self):
        with tempfile.TemporaryDirectory() as d:
            t, figs = viz.plot_spectral_report(self.sheaf, self.data, self.res, save_prefix=str(Path(d) / "s"))
            self.assertEqual(sorted(figs), ["cohomology", "eigenvectors", "sections", "spectra"])
            for k in figs:
                self.assertGreater((Path(d) / f"s_{k}.png").stat().st_size, 3_000)
            close(*figs.values())


class TestRestrictionMaps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study, cls.data, cls.ms, cls.res = rotation()

    def test_the_planted_direction_flips_are_ranked_first(self):
        rank = viz.rank_restriction_edges(self.data, sheaf=self.ms, by="max_angle_deg")
        self.assertEqual(set(rank["edge"].head(2)), set(self.study.truth))
        for by in ("frobenius", "relative_change"):
            r = viz.rank_restriction_edges(self.data, sheaf=self.ms, by=by)
            self.assertEqual(set(r["edge"].head(2)), set(self.study.truth), by)

    def test_edge_maps_are_consistent(self):
        m = viz.compare_restriction_maps(self.data, "G3", "G4", method="cca")
        du, dv = len(m.layers_u), len(m.layers_v)
        for g in m.groups:
            self.assertEqual(m.maps[g].shape, (du, dv))
        np.testing.assert_allclose(m.diff, m.maps[m.groups[1]] - m.maps[m.groups[0]])
        self.assertAlmostEqual(m.frobenius, float(np.linalg.norm(m.diff)))
        self.assertTrue(((m.angles_deg >= 0) & (m.angles_deg <= 90 + 1e-9)).all())

    def test_other_estimators(self):
        for method in ("regression", "procrustes"):
            t = viz.rank_restriction_edges(self.data, edges=[("G1", "G2"), ("G3", "G4")], method=method)
            self.assertEqual(len(t), 2)
            self.assertTrue((t["frobenius"] >= 0).all())

    def test_principal_angles(self):
        I = np.eye(4)
        np.testing.assert_allclose(viz.principal_angles(I[:, :2], I[:, :2]), [0, 0], atol=1e-6)
        np.testing.assert_allclose(viz.principal_angles(I[:, :2], I[:, 2:]), [90, 90], atol=1e-6)
        R = np.array([[np.cos(.3), -np.sin(.3)], [np.sin(.3), np.cos(.3)]])
        np.testing.assert_allclose(viz.principal_angles(I[:, :2], I[:, :2] @ R), [0, 0], atol=1e-6)   # same plane, rotated basis

    def test_errors(self):
        with self.assertRaises(ValueError):
            viz.compare_restriction_maps(self.data, "G1", "G2", method="nope")
        with self.assertRaises(ValueError):
            viz.compare_restriction_maps(self.data, "G1", "G2", reference="X")
        with self.assertRaises(ValueError):
            viz.rank_restriction_edges(self.data)                      # neither edges nor sheaf
        with self.assertRaises(ValueError):
            viz.edges_from_mapsheaf(apoptosis()[2])                    # a scalar sheaf has no matrix maps

    @needs_mpl
    def test_figure(self):
        with tempfile.TemporaryDirectory() as d:
            fig, maps = viz.plot_restriction_maps(self.data, sheaf=self.ms, max_edges=2, save=str(Path(d) / "m.png"))
            self.assertEqual(len(maps), 2)
            self.assertEqual({f"{m.u}-{m.v}" for m in maps}, set(self.study.truth))
            self.assertGreater((Path(d) / "m.png").stat().st_size, 3_000)
            close(fig)


class TestDensityScan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3)

        def blocks(m, loads):
            z = rng.normal(size=(m, len(loads)))
            X = rng.normal(size=(m, 15 * len(loads)))
            for i, ld in enumerate(loads):
                X[:, 15 * i:15 * (i + 1)] += ld * z[:, [i]]
            return X

        cls.X = pd.DataFrame(np.vstack([blocks(50, (1.0, 1.0, 1.0)), blocks(50, (1.0, 0.0, 1.0))]),
                             columns=[f"g{i:02d}" for i in range(45)])
        cls.g = pd.Series(["Normal"] * 50 + ["Disease"] * 50)
        cls.dens = np.geomspace(0.02, 0.4, 8)
        cls.boot = viz.bootstrap_scan(cls.X, cls.g, densities=cls.dens, method="pearson", n_boot=40, seed=1)

    def test_observed_curves_equal_those_of_compare_scans(self):
        sc = compare_scans(self.X, self.g, densities=self.dens, method="pearson", n_perm=5, seed=0)
        for m in self.boot.metrics:
            ref = sc.curves[sc.curves["group"] == "Normal"][m].to_numpy(float)
            np.testing.assert_allclose(self.boot.curves[m]["ref"].to_numpy(float), ref, rtol=1e-9, equal_nan=True)

    def test_curves_use_the_cores_scan_machinery(self):
        M = self.X.to_numpy(float)[:50]
        c = spectral_scan(full_weights(M, "pearson", "abs"), self.dens, False)
        np.testing.assert_allclose(self.boot.curves["gap"]["ref"], c["gap"], equal_nan=True)

    def test_intervals_and_difference_are_coherent(self):
        for m in self.boot.metrics:
            c, d = self.boot.curves[m], self.boot.diff[m]
            ok = c["ref_lo"].notna()
            self.assertTrue((c.loc[ok, "ref_lo"] <= c.loc[ok, "ref_hi"] + 1e-12).all())
            np.testing.assert_allclose(d["diff"], c["other"] - c["ref"], equal_nan=True)
            self.assertTrue(((d["lo"] > 0) | (d["hi"] < 0)).equals(d["differs"]))
        self.assertTrue(self.boot.top_densities["z"].abs().is_monotonic_decreasing)

    def test_the_planted_difference_is_found(self):
        reg = self.boot.regions
        self.assertGreater(len(reg), 0)
        self.assertTrue(set(reg["direction"]) <= {"other higher", "other lower"})

    def test_reproducible_and_validated(self):
        again = viz.bootstrap_scan(self.X, self.g, densities=self.dens, method="pearson", n_boot=40, seed=1)
        pd.testing.assert_frame_equal(again.regions, self.boot.regions)
        with self.assertRaises(ValueError):
            viz.bootstrap_scan(self.X, self.g, n_boot=5)
        with self.assertRaises(ValueError):
            viz.bootstrap_scan(self.X, self.g, metrics=("nope",))
        with self.assertRaises(ValueError):
            viz.bootstrap_scan(self.X, ["a", "b", "c"] * 33 + ["a"])
        with self.assertRaises(ValueError):
            viz.bootstrap_scan(self.X, self.g, reference="X")

    @needs_mpl
    def test_figure(self):
        with tempfile.TemporaryDirectory() as d:
            fig = viz.plot_scan_with_ci(self.boot, save=str(Path(d) / "s.png"))
            self.assertEqual(len(fig.axes), 2 * len(self.boot.metrics))
            self.assertGreater((Path(d) / "s.png").stat().st_size, 3_000)
            close(fig)


@needs_mpl
class TestFigureHelpers(unittest.TestCase):
    def test_save_and_close(self):
        _, data, sheaf, res = apoptosis()
        t = viz.compute_energy_tables(sheaf, data, res)
        fig = viz.plot_group_energy(t)
        with tempfile.TemporaryDirectory() as d:
            viz.save_figure(fig, Path(d) / "a.png")
            self.assertGreater((Path(d) / "a.png").stat().st_size, 1_000)
        viz.close_figure(fig)
        with self.assertRaises(TypeError):
            viz.save_figure(object(), "x.png")

    @needs_plotly
    def test_save_plotly_html(self):
        _, _, sheaf, res = apoptosis()
        fig = viz.plot_multilayer_network(sheaf, res, backend="plotly")
        with tempfile.TemporaryDirectory() as d:
            viz.save_figure(fig, Path(d) / "a.html")
            self.assertGreater((Path(d) / "a.html").stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main()
