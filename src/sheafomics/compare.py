"""Two-group comparison with permutation tests (the framework of Section 'Comparing two groups')."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse.linalg as spla

from .cohomology import cohomology
from .data import Dataset
from .sheaf import energies_from_fit
from .stats import auc, spectrum_summary_sparse


def permutation_pvalue(observed: float, null, two_sided: bool = True) -> float:
    """Empirical p-value (1 + #{null >= observed}) / (B + 1); never exactly zero."""
    null = np.asarray(null, float)
    hit = np.sum(np.abs(null) >= abs(observed)) if two_sided else np.sum(null >= observed)
    return float((1 + hit) / (len(null) + 1))


def fdr_bh(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


@dataclass
class ComparisonResult:
    reference: str
    other: str
    stats: pd.DataFrame            # trace, gap, Frobenius distance with permutation p-values
    relations: pd.DataFrame        # per relation: weights, sign agreement, energies, p_w and q_w
    patient: dict                  # patient-level energy summary
    patient_energy: pd.DataFrame = field(default_factory=pd.DataFrame)   # sample, group, energy
    spectra: dict = field(default_factory=dict)                          # {group: eigenvalues}
    params: dict = field(default_factory=dict)
    cohomology: dict = field(default_factory=dict)             # dim H0 / H1 of the pooled sheaf
    null: dict = field(default_factory=dict)                   # only with keep_null=True: permutation null distributions

    def significant(self, q: float = 0.05) -> pd.DataFrame:
        if "q_w" not in self.relations:
            raise ValueError("run compare_groups(..., relation_tests=True)")
        return self.relations[self.relations["q_w"] < q].sort_values("q_w")

    def summary(self) -> str:
        r = self.relations
        cols = ["label", "w_ref", "w_other", "E_diff"] + (["q_w"] if "q_w" in r else [])
        parts = [f"reference = {self.reference}, other = {self.other}", "",
                 self.stats.round(4).to_string(index=False), "",
                 "Relations with the largest energy increase:",
                 r.sort_values("E_diff", ascending=False).head(8)[cols].round(3).to_string(index=False)]
        if "q_w" in r:
            parts += ["", f"relations with a significant weight change (BH q < 0.05): {int((r['q_w'] < 0.05).sum())}"
                          f" of {len(r)}"]
        if self.cohomology:
            c = self.cohomology
            parts += ["", f"global sections (dim H0) = {c['h0']}, dim H1 = {c['h1']} "
                          f"({c['coords']} coordinates, {c['rows']} weighted relations)"]
        parts += ["", f"patient energy: ref {self.patient['mean_ref']:.2f}, other {self.patient['mean_other']:.2f}, "
                      f"AUC(other > ref) = {self.patient['auc']:.3f}"]
        return "\n".join(parts)


def center_within_groups(M, in_first, scale: bool = False) -> np.ndarray:
    """Subtract each group's own column mean (missing values ignored); returns a new array.

    ``in_first`` is a boolean mask for the first group; its complement is the second group.
    Within-group correlations are unchanged by this, but the pooled sample becomes exchangeable
    under the null "same correlation structure, different group means", which is what a
    label-permutation test of a correlation-based statistic needs (see ``compare_groups``).
    """
    out = np.array(M, dtype=float, copy=True)
    in_first = np.asarray(in_first, dtype=bool)
    for mask in (in_first, ~in_first):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # a column that is all-NaN in one group
            mu = np.nanmean(out[mask], axis=0)
        out[mask] -= np.where(np.isnan(mu), 0.0, mu)
        if scale:                                    # also remove differences in spread between the groups
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                sd = np.nanstd(out[mask], axis=0)
            out[mask] /= np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    return out


def _gap(L, tol_rel=1e-9, sparse=False):
    if sparse:
        return float(spectrum_summary_sparse(L)["gap"])
    lam = np.clip(np.linalg.eigvalsh(L.toarray()), 0, None)
    pos = lam[lam > tol_rel * lam[-1]]
    return float(pos[0]) if len(pos) else float("nan")


def compare_groups(sheaf, data: Dataset, reference: str | None = None, rule: str = "abs",
                   corr: str = "pearson", n_perm: int = 1000, seed: int = 0,
                   relation_tests: bool = True, center: bool = True, sparse: bool | None = None,
                   keep_null: bool = False, **weight_kw) -> ComparisonResult:
    """Compare two groups on one sheaf (:class:`Sheaf` or :class:`MapSheaf`).

    Group-specific weights (same prior signs) give one Laplacian per group. Statistics: trace
    difference, gap difference and Frobenius distance, each with a permutation p-value (group labels
    shuffled, weights re-estimated). With ``relation_tests`` every relation also gets a permutation
    p-value for its weight change and a Benjamini-Hochberg q-value (``p_w``, ``q_w``).
    Per-relation and per-patient energies use the *pooled* weights so both groups are scored
    against the same sheaf.

    ``center`` (default ``True``) subtracts each group's own mean from every coordinate
    before the weights are fitted and before the labels are permuted. The statistics depend only on
    within-group correlations, so the observed values do not change; what changes is the null. Without
    centering, shuffling labels mixes the two group means into both permuted groups, which inflates
    their correlations and narrows the permutation null (the sampling variance of a correlation shrinks
    as it grows), so a pure mean shift between groups could be reported as a structural difference.
    Set ``center=False`` to permute without centering.

    ``keep_null`` (default ``False``) keeps the permutation null distributions on the result
    (``result.null["statistics"]``: ``n_perm x 3`` differences of trace, gap and Frobenius distance; with
    ``relation_tests`` also ``result.null["relations"]``: ``n_perm x R`` weight differences). It only stores numbers
    that are computed anyway: every other output is identical. ``sheafomics.viz.plot_permutation_null`` draws them.

    With a :class:`MapSheaf` the matrix maps are re-estimated on every fit (each group, each permutation), so the
    Frobenius distance also reacts to a change in the *direction* of a relation, not only in its strength.
    ``sparse`` (default: automatic above 1500 coordinates) uses partial eigensolvers for the gap and skips the
    stored spectra.

    ``data`` should already be standardised with pooled parameters (``Dataset.standardise``).
    The parameter-free rule ``"abs"`` keeps the two groups on a common scale.
    """
    if data.groups is None:
        raise ValueError("data needs group labels")
    labels = sorted(data.groups.unique())
    if len(labels) != 2:
        raise ValueError(f"exactly two groups required, found {labels}")
    ref = reference if reference is not None else ("Normal" if "Normal" in labels else labels[0])
    if ref not in labels:
        raise ValueError(f"reference {ref!r} not among {labels}")
    oth = [g for g in labels if g != ref][0]
    if center not in (True, False, "mean", "standardise"):
        raise ValueError("center must be True, False, 'mean' or 'standardise'")
    M = data.matrix(sheaf.coords)
    in_ref = (data.groups == ref).to_numpy()
    if min(in_ref.sum(), (~in_ref).sum()) < 5:
        raise ValueError("each group needs at least 5 samples")
    if center:
        M = center_within_groups(M, in_ref, scale=(center == "standardise"))   # fitting and permuting; energies use ``data``
    Mr, Mo = M[in_ref], M[~in_ref]
    use_sparse = (len(sheaf.coords) > 1500) if sparse is None else bool(sparse)

    fr, fo = sheaf.fit(Mr, rule, corr, **weight_kw), sheaf.fit(Mo, rule, corr, **weight_kw)
    wr, rr, wo, ro = fr.w, fr.r, fo.w, fo.r
    Lr, Lo = fr.laplacian(), fo.laplacian()
    trace_r, trace_o = float(Lr.diagonal().sum()), float(Lo.diagonal().sum())
    gap_r, gap_o = _gap(Lr, sparse=use_sparse), _gap(Lo, sparse=use_sparse)
    obs_wdiff = wo - wr
    obs = (trace_o - trace_r, gap_o - gap_r, float(spla.norm(Lo - Lr, "fro")))

    rng = np.random.default_rng(seed)
    nr, N, R = len(Mr), len(M), len(wr)
    null = np.empty((n_perm, 3))
    null_w = np.empty((n_perm, R)) if relation_tests else None
    for b in range(n_perm):
        p = rng.permutation(N)
        fa = sheaf.fit(M[p[:nr]], rule, corr, **weight_kw)
        fb = sheaf.fit(M[p[nr:]], rule, corr, **weight_kw)
        La, Lb = fa.laplacian(), fb.laplacian()
        null[b] = (float(La.diagonal().sum() - Lb.diagonal().sum()),
                   _gap(La, sparse=use_sparse) - _gap(Lb, sparse=use_sparse), float(spla.norm(La - Lb, "fro")))
        if relation_tests:
            null_w[b] = fa.w - fb.w
    pvals = [permutation_pvalue(obs[0], null[:, 0]), permutation_pvalue(obs[1], null[:, 1]),
             permutation_pvalue(obs[2], null[:, 2], two_sided=False)]
    st = pd.DataFrame({
        "statistic": ["trace", "gap (smallest non-zero eigenvalue)", "Frobenius distance"],
        "reference": [trace_r, gap_r, np.nan], "other": [trace_o, gap_o, np.nan],
        "difference (other - reference)": list(obs), "p": pvals})

    Mfull = data.matrix(sheaf.coords)
    fp = sheaf.fit(Mfull, rule, corr, **weight_kw)
    rowE, total, _ = energies_from_fit(Mfull, fp)
    prior = sheaf.signs
    rel = pd.DataFrame({
        "kind": sheaf.kinds, "label": sheaf.labels, "prior_sign": prior,
        "w_ref": wr, "w_other": wo, "w_diff": obs_wdiff,
        "sign_ok_ref": np.sign(rr) == prior, "sign_ok_other": np.sign(ro) == prior,
        "E_ref": rowE[in_ref].mean(0), "E_other": rowE[~in_ref].mean(0)})
    rel["E_diff"] = rel["E_other"] - rel["E_ref"]
    if relation_tests:
        p_w = np.array([permutation_pvalue(obs_wdiff[k], null_w[:, k]) for k in range(R)])
        rel["p_w"], rel["q_w"] = p_w, fdr_bh(p_w)
    patient = {"mean_ref": float(total[in_ref].mean()), "mean_other": float(total[~in_ref].mean()),
               "auc": auc(total[~in_ref], total[in_ref])}
    pe = pd.DataFrame({"sample": data.X.index, "group": data.groups.to_numpy(), "energy": total})
    spectra = {} if use_sparse else {ref: np.clip(np.linalg.eigvalsh(Lr.toarray()), 0, None),
                                     oth: np.clip(np.linalg.eigvalsh(Lo.toarray()), 0, None)}
    params = {"rule": rule, "corr": corr, "n_perm": n_perm, "seed": seed, "relation_tests": relation_tests,
              "center": center, "sparse": use_sparse, "maps_estimated": hasattr(sheaf, "add_edge"),
              "n_relations": R, "n_coordinates": len(sheaf.coords), "n_ref": int(nr), "n_other": int(N - nr)}
    kept = {}
    if keep_null:                  # opt-in (n_perm x R numbers): lets sheafomics.viz draw the nulls; results unchanged
        kept = {"statistics": null} | ({"relations": null_w} if relation_tests else {})
    return ComparisonResult(ref, oth, st, rel, patient, pe, spectra, params, cohomology(fp.delta, fp.w, sparse=use_sparse),
                            kept)
