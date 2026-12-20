"""Missing layers and missing values: nothing is imputed; diagnostics and cohomology (with 2-cells) still work."""
import numpy as np

from sheafomics import Dataset, central_dogma, compare_groups, diagnose, simulate_apoptosis

study = simulate_apoptosis(m=80, seed=0)
X = study.data.X.copy()
X = X.drop(columns=[("BCL2", "PROT"), ("MCL1", "PROT")])                       # two proteins not measured
X = X.mask(np.random.default_rng(0).random(X.shape) < 0.05)                    # 5% of values missing at random
data, _ = Dataset(X, study.data.groups).standardise()
sheaf = central_dogma(data.stalks, study.edges)
print("coordinates %d, relations %d (relations that need a missing layer are simply absent)" % (len(sheaf.coords), len(sheaf.labels)))
print("data checks:", diagnose(data, sheaf) or "no concerns")
res = compare_groups(sheaf, data, n_perm=100, seed=0)
print(res.stats.round(3).to_string(index=False))
print("cohomology (graph):", sheaf.cohomology(), "\ncohomology (with 2-cells):", sheaf.cohomology(two_cells=True))
