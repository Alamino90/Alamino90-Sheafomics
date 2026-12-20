"""Template: how to use your own data (replace the three tables below)."""
import numpy as np
import pandas as pd

from sheafomics import Dataset, central_dogma, compare_groups

# 1. one samples x genes table per layer (layers may cover different genes)
samples = [f"S{i}" for i in range(60)]
rng = np.random.default_rng(0)
rna = pd.DataFrame(rng.normal(size=(60, 4)), index=samples, columns=["G1", "G2", "G3", "G4"])
prot = pd.DataFrame(rna[["G1", "G2"]].to_numpy() * 0.8 + rng.normal(size=(60, 2)),
                    index=samples, columns=["G1", "G2"])            # protein only for two genes
groups = pd.Series(["Normal"] * 30 + ["Disease"] * 30, index=samples)

# 2. an edge table with a prior sign (+1 co-vary, -1 oppose)
edges = pd.DataFrame({"source": ["G1", "G2", "G3"], "target": ["G2", "G3", "G4"], "sign": [1, 1, -1]})

# 3. build, standardise (pooled), compare
data = Dataset.from_layers({"RNA": rna, "PROT": prot}, groups=groups)
data, _ = data.standardise()
sheaf = central_dogma(data.stalks, list(zip(edges.source, edges.target, edges.sign)))
print(compare_groups(sheaf, data, n_perm=200).summary())
