"""Basic example (mirrors Tutorial 01): toy sheaf by hand, then a first two-group comparison.
    python examples/basic_example.py"""
import warnings
import numpy as np
from sheafomics import Sheaf, compare_groups, global_sections, simulate_apoptosis

warnings.filterwarnings("ignore")

# 1. a three-gene sheaf built by hand (gene C has no protein layer)
sheaf = Sheaf({"A": ["RNA", "PROT"], "B": ["RNA", "PROT"], "C": ["RNA"]})
sheaf.add_within("A", "RNA", "PROT", +1)
sheaf.add_within("B", "RNA", "PROT", +1)
sheaf.add_between("A", "B", +1)
sheaf.add_between("B", "C", -1)
w = np.ones(len(sheaf.labels))
eigenvalues, summary = sheaf.stats(w)
print("relations:", sheaf.labels)
print("eigenvalues:", np.round(eigenvalues, 3), "| global sections:", global_sections(sheaf.delta, w).shape[1])
print("self-checks:", sheaf.check(w))

# 2. first comparison on the built-in synthetic study (known planted effects)
study = simulate_apoptosis(m=60, seed=1)
data, _ = study.data.standardise()
result = compare_groups(study.sheaf(), data, reference="Normal", n_perm=200, seed=0)
print("\n" + result.summary())
print("\nflagged (BH q < 0.05):", list(result.significant()["label"]))
print("planted              :", list(study.truth))
