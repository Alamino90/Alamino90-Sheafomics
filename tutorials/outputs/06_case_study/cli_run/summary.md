# sheafomics report

Reference group: **Normal**; other group: **Disease**  
Samples: 60 vs 60; 17 coordinates, 24 relations; weight rule `abs`, pearson correlation; 500 permutations (seed 0).

## Global statistics

| statistic | reference | other | difference (other - reference) | p |
|---|---|---|---|---|
| trace | 23.9 | 25 | 1.19 | 0.561 |
| gap (smallest non-zero eigenvalue) | 0.0795 | 0.0565 | -0.023 | 0.723 |
| Frobenius distance | nan | nan | 2.62 | 0.00399 |

Primary outputs are the **Frobenius distance** and the relation-level results below. The trace and gap differences were weak detectors in the synthetic validation (see README) and should be read together with the relation weights.

## Relations with a significant weight change (BH q < 0.05)

| label | w_ref | w_other | w_diff | p_w | q_w |
|---|---|---|---|---|---|
| TP53: CNV->RNA | 0.0989 | 0.618 | 0.519 | 0.002 | 0.016 |
| BAX: RNA->PROT | 0.763 | 0.248 | -0.515 | 0.002 | 0.016 |
| CASP8: METH->RNA | 0.223 | 0.788 | 0.565 | 0.002 | 0.016 |
| MCL1: CNV->RNA | 0.154 | 0.585 | 0.431 | 0.00599 | 0.0359 |

## Largest energy increases

| label | E_ref | E_other | E_diff |
|---|---|---|---|
| BAX: RNA->PROT | 0.379 | 0.619 | 0.24 |
| MCL1: CNV->RNA | 0.343 | 0.574 | 0.232 |
| TP53: CNV->RNA | 0.339 | 0.528 | 0.189 |
| TP53-BAX [RNA] | 0.372 | 0.536 | 0.165 |
| TP53-BCL2 [RNA] | 0.273 | 0.429 | 0.156 |
| CASP8-CASP3 [RNA] | 0.375 | 0.528 | 0.152 |
| MCL1-BAX [PROT] | 0.306 | 0.417 | 0.111 |
| BAX-CASP3 [RNA] | 0.425 | 0.476 | 0.0505 |
| TP53-BAX [PROT] | 0.339 | 0.381 | 0.042 |
| XIAP: CNV->RNA | 0.14 | 0.172 | 0.032 |

## Data checks

- the spread of many coordinates differs between the groups (90th percentile of the SD ratio 6.9); consider compare.center = 'standardise' (calibrated under variance changes; costs a little relation-level power)

## Sign agreement with the prior

2 of 24 relations have a data correlation whose sign disagrees with the prior sign in at least one group. They are listed in `relations.csv`.

Cohomology of the pooled sheaf: dim H0 = 1 (global sections), dim H1 = 8.


Patient energy: Normal 8.14, Disease 9.33, AUC(Disease > Normal) = 0.558.

![summary](figure.png)

_Correlation is not causation: prior signs are assumptions, and differences are descriptive until confirmed on independent data._