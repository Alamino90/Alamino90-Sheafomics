# Validation: variance change, three groups, modules and traits

## 1. Variance change (null study, 100 seeds, 60 samples per group, 100 permutations): rejection rate at p < 0.05

| centering | trace | gap | Frobenius |
|---|---|---|---|
| True | 0.06 | 0.11 | 0.01 |
| standardise | 0.01 | 0.03 | 0.01 |

## 2. Three groups (omnibus test, 30 seeds, 60 samples per group, 100 permutations)

| design | omnibus rejection at p < 0.05 |
|---|---|
| two subtypes with planted lesions | 1.00 |
| no difference (null) | 0.07 |

## 3. Module detection and trait association (30 synthetic studies: 3 modules x 20 genes + 15 background, 120 samples)

| method | median adjusted Rand index | trait1 linked to module 2 (q < 0.05) | trait2 (noise) linked to any module (q < 0.05) |
|---|---|---|---|
| tom | 0.81 | 1.00 | 0.03 |
| spectral | 0.70 | 1.00 | 0.07 |

Runtime 20 s.
