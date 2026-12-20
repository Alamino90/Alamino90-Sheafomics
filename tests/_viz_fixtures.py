"""Shared fixtures of the sheafomics.viz tests (cached, headless Matplotlib)."""
import os
import warnings

os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")

from sheafomics import compare_groups, matrix_maps, simulate_apoptosis, simulate_rotation_chain  # noqa: E402

_CACHE = {}


def apoptosis(m=60, seed=1, n_perm=40):
    """(study, standardised data, sheaf, compare_groups result) of the scalar apoptosis simulation."""
    key = ("apo", m, seed, n_perm)
    if key not in _CACHE:
        study = simulate_apoptosis(m=m, seed=seed)
        data, _ = study.data.standardise()
        sheaf = study.sheaf()
        res = compare_groups(sheaf, data, reference="Normal", n_perm=n_perm, seed=0)
        _CACHE[key] = (study, data, sheaf, res)
    return _CACHE[key]


def rotation(m=120, seed=2, flip=(2, 3), n_perm=20):
    """(study, data, MapSheaf, result) of the rotation chain whose edges 2 and 3 flip direction."""
    key = ("rot", m, seed, flip, n_perm)
    if key not in _CACHE:
        study = simulate_rotation_chain(m=m, seed=seed, flip=flip)
        data, _ = study.data.standardise()
        ms = matrix_maps(study.stalks, [(u, v) for u, v, _ in study.edges], method="cca", within=())
        res = compare_groups(ms, data, reference="Normal", n_perm=n_perm, seed=0)
        _CACHE[key] = (study, data, ms, res)
    return _CACHE[key]
