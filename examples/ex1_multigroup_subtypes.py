"""Three groups (Normal, two subtypes with different planted lesions): omnibus, pairwise and per-relation tests."""
from sheafomics import SUBTYPE_TRUTH, compare_multi, simulate_apoptosis_subtypes

study = simulate_apoptosis_subtypes(m=60, seed=0)
data, _ = study.data.standardise()
res = compare_multi(study.sheaf(), data, n_perm=200, seed=0)
print(res.summary())
print("\nplanted:", SUBTYPE_TRUTH)
print("flagged (BH q < 0.05):", list(res.significant()["label"]))
