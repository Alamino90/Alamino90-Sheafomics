"""A change in the DIRECTION of relations (rotation flips): scalar sheaf vs matrix-map sheaves, plus cohomology."""
from sheafomics import compare_groups, simulate_rotation_chain

study = simulate_rotation_chain(m=100, seed=0)
data, _ = study.data.standardise()
for name, sheaf in [("scalar same-layer", study.scalar_sheaf()), ("cca", study.map_sheaf("cca")),
                    ("regression", study.map_sheaf("regression")), ("procrustes", study.map_sheaf("procrustes"))]:
    r = compare_groups(sheaf, data, n_perm=100, seed=0, relation_tests=False)
    print(f"{name:18s} Frobenius p = {r.stats.set_index('statistic').loc['Frobenius distance', 'p']:.3f}  H0/H1 = {r.cohomology['h0']}/{r.cohomology['h1']}")
print("flipped edges:", study.truth)
