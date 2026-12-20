## Tools

- Claude (Anthropic), accessed through the claude.ai chat interface using Claude Sonnet 5.5, was used during December 2026 to develop the visualisation package, tutorials, and repository files. ChatGPT (OpenAI), powered by GPT-6, was additionally used for further checking, review, and verification of the materials.

## What the assistant did (as far as the record shows)

- Built `sheafomics.viz` from standalone visualisation scripts supplied by the owner: porting, the backend/adapter layer,
  optional-dependency handling, new figures (relations, data overview, multi-group, modules, WGCNA baseline, Hodge, sheaf design,
  permutation nulls, interactive versions), the report writer and the command-line entry point.
- Wrote and ran tests (integration tests against core numbers, architecture tests, golden-number regression tests, tutorial checks),
  CI workflows, the documentation (`docs/VIZ.md`, README sections, CHANGELOG, `docs/viz/ARCHITECTURE.md`) and the repository files for GitHub.
- Made the small core edits requested by the owner (report figures optional without Matplotlib, opt-in `keep_null`), integrated the
  tutorial package and rebuilt its notebooks, and redesigned the Matplotlib network figure.
- Renamed the project to SheafOmics throughout (folders, files, imports, text), removed version history and roadmap items from the
  documentation, and added the owner-supplied logo.
- Compared the package with existing software from web sources, and ran the tests on Python 3.9 to 3.13, including the oldest
  declared dependency versions.

## Human responsibility

- The repository owner confirms that all AI-assisted outputs were reviewed, edited, and validated. The overall research concept, scientific design, methodological plans, sheaf construction, statistical framework, selection of statistical tests, analytical decisions, and interpretation of results originated from the author's scientific input and direction. The author retains full responsibility for the accuracy, originality, scientific integrity, and licensing of all materials contained in this repository.
- Machine checks that exist independently of any assistant: 266 automated tests, recorded reference numbers (`tests/golden_reference.json`)
  and a SHA-256 manifest of the core modules (`tests/core_manifest.json`).
