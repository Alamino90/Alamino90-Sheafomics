"""WGCNA-style workflow on synthetic data: modules, eigengenes, trait association, and a group scan."""
from sheafomics import (adjusted_rand_index, compare_scans, detect_modules, module_eigengenes, module_membership,
                      module_trait, simulate_module_study)

ms = simulate_module_study(seed=0)                     # 3 modules; trait1 follows module 2; module 1 dissolves in Disease
labels = detect_modules(ms.X, "tom")
print("modules found:", labels.value_counts().sort_index().to_dict(), "| ARI vs truth: %.2f" % adjusted_rand_index(ms.modules, labels))
eig = module_eigengenes(ms.X, labels)
print(module_trait(eig, ms.traits).round(3).to_string(index=False))
print("top hubs of module 2:", list(module_membership(ms.X, labels, eig).query("module == 2").head(3)["gene"]))
scan = compare_scans(ms.X, ms.groups, densities=(0.05, 0.1, 0.2), metrics=("gap", "trace"), n_perm=100, seed=0)
print(scan.stats.round(3).to_string(index=False))
