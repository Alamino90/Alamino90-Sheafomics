"""End-to-end demo on the synthetic 7-gene study (mirrors Case study 2 of the paper)."""
from sheafomics import Network, compare_groups, simulate_apoptosis

study = simulate_apoptosis(m=200, seed=0)             # Normal vs Disease with planted effects
data, standardiser = study.data.standardise()         # one standardisation for both groups
sheaf = study.sheaf()                                  # multi-layer 'central dogma' template

w, r = sheaf.fit_weights(data)                         # |corr| weights on pooled samples
print("self-checks:", sheaf.check(w))
_, s = sheaf.stats(w)
print({k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()})

result = compare_groups(sheaf, data, reference="Normal", n_perm=500, seed=0)
print("\n" + result.summary())

print("\nSign audit (0 = consistent, >0 = frustrated):")
print(sheaf.sign_audit(w).to_string(index=False))

# the plain graph case on the mRNA layer only
rna = data.X.xs("RNA", axis=1, level=1)
for g, idx in data.groups.groupby(data.groups).groups.items():
    net = Network.from_correlation(rna.loc[idx], weights="abs", density=0.5)
    print(f"\n{g}: ", {k: round(v, 3) if isinstance(v, float) else v for k, v in net.stats().items()})
