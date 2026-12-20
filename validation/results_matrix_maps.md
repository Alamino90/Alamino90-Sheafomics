# Validation: matrix-valued maps and cohomology

Rotation chain (6 genes x 2 layers; direction of 2 of 5 relations flips; 100 samples per group, 100 permutations, 30 seeds). Rejection rate of the Frobenius test at p < 0.05.

| sheaf | direction flips (power) | no change (false positives) |
|---|---|---|
| scalar (same-layer) | 0.00 | 0.03 |
| cca | 1.00 | 0.10 |
| regression | 1.00 | 0.13 |
| procrustes | 1.00 | 0.07 |

Cohomology of the 7-gene apoptosis sheaf: 17 coordinates, 24 relations, dim H0 = 1, dim H1 = 8 (balanced prior signs; H1 = 24 - 17 + 1).

Runtime 52 s.

100-seed null (seeds 1000-1099, no direction change), Frobenius rejection at p < 0.05: scalar 0.08, cca 0.04, regression 0.03, procrustes 0.05.
