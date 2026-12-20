SheafOmics validation; sheaf: 60 samples per group, 100 permutations, 100 seeds; scan/WGCNA: 60 genes, 100 samples per group, 100 permutations, 40 seeds; cells are rejection rates at p < 0.05

A. sheaf comparison, null study, group 2 shifted by s sd on every coordinate
| shift | centering | trace | gap | Frobenius | relations q<0.05 per run |
|---|---|---|---|---|---|
| 0 sd | no centering (center=False) | 0.00 | 0.03 | 0.00 | 0.00 |
| 1 sd | no centering (center=False) | 0.08 | 0.09 | 0.09 | 0.05 |
| 2 sd | no centering (center=False) | 0.10 | 0.07 | 0.23 | 0.40 |
| 0 sd | centred (default) | 0.01 | 0.01 | 0.00 | 0.00 |
| 1 sd | centred (default) | 0.01 | 0.01 | 0.00 | 0.00 |
| 2 sd | centred (default) | 0.01 | 0.01 | 0.00 | 0.00 |

D. sheaf comparison, null study, group 2 coordinates rescaled by exp(s z), z ~ N(0,1) per coordinate
| s | centering | trace | gap | Frobenius | relations q<0.05 per run |
|---|---|---|---|---|---|
| 0.5 | no centering (center=False) | 0.01 | 0.09 | 0.01 | 0.00 |
| 1.0 | no centering (center=False) | 0.04 | 0.14 | 0.01 | 0.00 |
| 0.5 | centred (default) | 0.01 | 0.05 | 0.01 | 0.00 |
| 1.0 | centred (default) | 0.06 | 0.11 | 0.01 | 0.00 |

B. density scan (Pearson, |r| weights), null structure, group 2 shifted gene by gene by s sd
| shift | centering | trace area | gap area | components area |
|---|---|---|---|---|
| 0 sd | no centering (center=False) | 0.05 | 0.05 | 0.02 |
| 1 sd | no centering (center=False) | 0.08 | 0.08 | 0.15 |
| 2 sd | no centering (center=False) | 0.50 | 0.02 | 0.15 |
| 0 sd | centred (default) | 0.05 | 0.05 | 0.02 |
| 1 sd | centred (default) | 0.05 | 0.05 | 0.02 |
| 2 sd | centred (default) | 0.05 | 0.05 | 0.02 |

C. density scan (sheafomics) vs WGCNA-style baseline (power 6, unsigned, Pearson), same data, centering on
| design | scan: trace / gap / components | WGCNA-style: mean connectivity / adjacency distance / TOM distance |
|---|---|---|
| no difference | 0.05 / 0.05 / 0.02 | 0.05 / 0.02 / 0.05 |
| mean shift 2 sd | 0.05 / 0.05 / 0.02 | 0.05 / 0.02 / 0.05 |
| moderate structural change (block loading 1.0 -> 0.6) | 1.00 / 0.15 / 0.02 | 1.00 / 1.00 / 1.00 |
| strong structural change (block loading 1.0 -> 0) | 1.00 / 0.08 / 0.52 | 1.00 / 1.00 / 1.00 |

C2. WGCNA-style baseline, mean shift 2 sd, with and without centering
| centering | mean connectivity / adjacency distance / TOM distance |
|---|---|
| off | 0.02 / 0.00 / 0.00 |
| on | 0.05 / 0.02 / 0.05 |

E. planted-effect study (30 seeds; global statistics: m=200 per group, relation tests: m=150, 200 permutations)
| check | no centering (center=False) | centering (center=True, default) |
|---|---|---|
| Frobenius: rejection at full / half / no effect (m=200) | 1.00 / 0.97 / 0.00 | 1.00 / 0.97 / 0.00 |
| trace: rejection at full / half / no effect (m=200) | 0.43 / 0.03 / 0.07 | 0.40 / 0.03 / 0.07 |
| gap: rejection at full / half / no effect (m=200) | 0.07 / 0.10 / 0.03 | 0.07 / 0.13 / 0.03 |
| relation test: planted TP53-BAX [RNA] flagged (m=150, q<0.05) | 0.10 | 0.03 |
| relation test: planted TP53: CNV->RNA flagged (m=150, q<0.05) | 1.00 | 1.00 |
| relation test: planted MCL1: CNV->RNA flagged (m=150, q<0.05) | 1.00 | 1.00 |
| relation test: planted BAX: RNA->PROT flagged (m=150, q<0.05) | 1.00 | 1.00 |
| relation test: planted CASP8: METH->RNA flagged (m=150, q<0.05) | 1.00 | 1.00 |
| relation test: unaltered relations flagged, mean of 19 (m=150) | 7.1 | 4.8 |
| relation test: seeds with any discovery when there is no effect (m=150) | 0.00 | 0.00 |

(227 s)
