# Real dataset (to be added)

Put the real public dataset here, in the same format as `../apoptosis_demo/`:

| File | Format |
|---|---|
| one file per layer (`rna.csv`, `prot.csv`, ...) | CSV/TSV, sample ids in the first column, genes in columns (or rows: set `GENES_IN`) |
| `samples.csv` | columns `id`, `group` (+ optional numeric traits) |
| `edges.csv` | columns `source`, `target`, `sign` (+1/-1); optional — without it Tutorial 06 uses `signed_coexpression` |
| `config.json` | optional, for `sheafomics run` (copy from `../apoptosis_demo/config.json`) |

Then open `tutorials/06_real_dataset_case_study.ipynb`, set `USE_DEMO = False` and fill in the settings cell.
Record the accession/DOI, citation and licence in a `SOURCE.md` next to the files. Do not commit data you may not redistribute.
