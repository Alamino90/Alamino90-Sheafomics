# SheafOmics tutorials (for sheafomics 1.0.0)

Six executable Jupyter notebooks that take a researcher who has never used SheafOmics from installation to a complete,
interpreted analysis in 20–30 minutes. Every notebook is **saved with its real outputs and figures** (they were run top to
bottom) and uses **synthetic data with known planted effects** unless stated otherwise.

| # | Notebook | You learn | Time |
|---|---|---|---|
| 01 | `01_getting_started` | install, a sheaf by hand, Laplacian, energy, first comparison | 10 min |
| 02 | `02_data_preparation` | file formats, messy data, missing values, normalisation, `diagnose`, CLI check | 15 min |
| 03 | `03_core_analysis` | relations, weights, spectrum, global sections, cohomology (H0/H1/H2), energy, matrix maps | 25 min |
| 04 | `04_statistical_analysis` | permutation tests from scratch, BH/Holm, bootstrap CIs, 3 groups, density scan, calibration and power | 30 min |
| 05 | `05_visualization` | every `sheafomics.viz` figure (network with a gene-focus view), WGCNA baseline, Hodge, one-call report, export | 20 min |
| 06 | `06_real_dataset_case_study` | **template** for the real dataset (runs on a synthetic stand-in), WGCNA comparison, reproducibility record | 20–30 min |

## Quick start

```bash
# from the sheafomics repository root (this folder is <repo>/tutorials)
pip install -e ".[all]"          # sheafomics + matplotlib (+ plotly, pyyaml, networkx)
pip install jupyterlab           # to open the notebooks
cd tutorials/notebooks && jupyter lab
```

No Jupyter? From the `tutorials` folder run the plain scripts: `python examples/basic_example.py`, `statistical_example.py`, `visualization_example.py`.

## Folder layout

```
notebooks/   01..06 .ipynb (executed, with outputs)
data/        apoptosis_demo (CLI-ready study + config.json), raw_messy (deliberately untidy, Tutorial 02),
             subtypes_demo (3 groups), module_demo (modules + traits), rotation_demo (direction changes),
             real_dataset/ (EMPTY - put the real data here, see its README)
examples/    basic_example.py, statistical_example.py, visualization_example.py
outputs/     files written by the notebooks (clean tables, figures, report, run record)
tools/       build_notebooks.py (rebuilds + re-executes notebooks), nb_src/*.py (notebook sources), dump_nb.py
PROJECT_MEMORY.md   compact context file for continuing this work with an AI assistant (saves tokens)
```

## Editing / regenerating the notebooks

Notebook sources are plain "percent" files in `tools/nb_src/` (`# %% [markdown]` / `# %%`).

```bash
python tools/build_notebooks.py            # rebuild and execute all six (about 1.5 min)
python tools/build_notebooks.py 04         # only notebook 04
python tools/build_notebooks.py --no-exec  # write notebooks without outputs
```
The builder needs only numpy, pandas, scipy and matplotlib; it fails with the offending cell if any code breaks.

## Principles

1. **Every tutorial executes** from the first to the last cell (checked by the builder).
2. **Expected outputs are shown** - tables, figures, printed results are stored in the notebooks.
3. **No invented science** - synthetic and real data are always labelled; Tutorial 06 stays a template until real data are added.
