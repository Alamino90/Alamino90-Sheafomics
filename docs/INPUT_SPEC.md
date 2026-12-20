# Input specification

See the README for the config file. Rules enforced by `sheafomics check`:

- Layer files: sample ids in the first column; values numeric (non-numeric become missing); genes in columns, rows or `auto`
  (auto compares the file's labels with the node ids in the edge table).
- Samples present in **all** layer files are used; each needs a group label; exactly two groups.
- Edge table: `source`, `target`; `sign` (+1/-1) is required by `central_dogma`; no self-loops, no duplicates (A-B equals B-A).
- Edges that mention nodes without data raise an error, or are dropped with `data.on_missing_node: drop`.
- `weights.rule` in `abs, minmax, max, robust, rank, fisher, power`; `weights.standardise` in `z, robust, none`
  (parameters are fitted once on the pooled samples and shared by both groups).
- `compare.permutations` >= 20; use >= 1000 (preferably 10000) for reported p-values.
- `compare.center` (default `true`): subtract each group's own mean from every coordinate before fitting weights and
  permuting labels, so that a difference in group means is not mistaken for a difference in correlation structure.
  `false` permutes without centering. Same for `scan.center`.
- Missing values: the sheaf comparison and the density scan both ignore them pair by pair (a gene with a few missing values keeps
  its edges). In the scan a pair needs at least 5 shared observations to get a
  non-zero weight; the sheaf comparison applies no such minimum, so check how many values each relation has left.

Principle: whatever the user supplies is compiled to **relations between (node, layer) coordinates**; every
statistic is computed from that one structure.

## Scan mode

`sheafomics scan` needs only the layer files and the samples table (plus `genes_in: columns` or `rows`; `auto` needs an edge table).
It takes the first layer (or `scan.layer`), builds a correlation network per group at each density in `scan.densities`
and compares the curves. Edges and templates are ignored. `scan.center` works as `compare.center` above.

## Template `matrix_maps`

`template: matrix_maps` with `template_options: {method: cca|regression|procrustes, layers: [RNA, PROT], n_components: 2, ridge: 1e-6,
within: [...]}`. The edge table needs only `source` and `target` (signs are ignored). Each edge needs enough complete samples
(at least 10 and 3x the number of coordinates involved) in every group and in every permutation; otherwise the run stops with a
message naming the edge. `procrustes` needs the same number of layers on both nodes.
