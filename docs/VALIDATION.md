# Release validation

Validation date: 2026-12-10. This release was prepared in a separate directory. The source project was not a Git repository; no source history, branches or remotes were changed. Snapshotted source files and `main.tex` remained hash-identical. No training, real-data sampling, new classifier evaluation, or new research result was performed for this release.

## Checks executed

- Created a clean Python 3.12.3 virtual environment and installed the three pinned figure dependencies plus their resolved dependencies from PyPI. The local pip cache stalled during the first attempts; a cache-free installation succeeded. No version pins were relaxed.
- In that clean environment, `pip check`, the archive verifier, and figure/table reconstruction passed. All 12 tables' numeric columns were exactly equal and all three PNG files were byte-identical to the archives. The three PDF files differed in bytes (including embedded font streams), so clean-environment PDF byte equivalence is not claimed. The resolved dependency versions are recorded in `requirements/figures-validated-lock.txt`.
- Reconstructed all three figures (PDF and PNG) and all 12 paper tables using the recorded figure environment. Six image/PDF files were byte-identical to the archived versions; every numeric table column was exactly equal. Source-locator strings intentionally change to the release layout.
- Verified all 34 archived result/figure/table files against original source hashes and checked the rounded main SVM/RF results.
- Downloaded the public Booth code at the pinned full commit and verified all 30 files in both local copies. No raw data were downloaded.
- Checked syntax and the `--help` interface of all 25 non-test entry points using the existing experiment environment. This checks imports and argument parsing, not full experimental execution.
- Ran seven primary-sweep tests on synthetic arrays: deterministic/nested anchors, participant separation, ratio tie-breaking and seed/participant aggregation. Ran three within-person extension tests on synthetic arrays/source-hash fixtures: balanced extension blocks, unchanged prefixes/eyes and split provenance, and the Torch-free evaluator import. All ten passed without fitting models.
- Independently tested the new parent finalizer on temporary synthetic completion records: valid check-only and marker-writing cases passed, and 14 incomplete/inconsistent/changed-artifact cases were rejected while preserving an existing marker.
- Three independent agents reviewed reproducibility, publishability/licensing, and scientific concordance. Their must-fix findings were integrated: an absent parent completion-marker writer, missing safe help guards, missing publication-summary builder, and hardcoded historical recovery claims.
- The final selected text inventory was checked for known credential patterns and private absolute paths. This was a bounded pattern/readback review, not a guarantee that automated scanning detects every possible sensitive value.

## Lightweight commands

With the figures environment:

```powershell
.\.venv-figures\Scripts\python.exe scripts/verify_release.py
.\.venv-figures\Scripts\python.exe scripts/build_paper_figures.py --output reproduced-check
```

With the experiment environment and fetched reference source:

```powershell
python scripts/fetch_reference.py --check-only
python -m unittest discover -s scripts -p test_augmentation_sweep.py -v
python -m unittest discover -s scripts -p test_medium_sweep_10x.py -v
python scripts/run_feature_transformer.py --help
python scripts/run_augmentation_sweep.py --help
```

Use the experiment interpreter in place of `python`. Run the two test files in separate processes: the primary tests import Torch, while the extension's memory-isolation test checks that it has not been imported. `test_within_medium_fm.py` requires prepared data and is not a fresh-clone smoke test; it was retained as a research-stage test and was not run during release preparation. Avoid indiscriminate `test_*.py` discovery before preparing its inputs.

## Release-only changes

Numerical model logic, configuration values and archived results were retained. The following operational changes were made only in this separate release:

- Figure builder accepts portable `--source-root` and `--output` paths, writes relative manifest paths, and protects archived `paper/` output.
- Scripts previously lacking CLI parsers now handle `--help` before starting work. The adapted-stage wrapper forwards remaining stage arguments after validating its module name.
- `fetch_reference.py` obtains and hash-verifies the exact upstream code without republishing a duplicate tree.
- `finalize_within_parent.py` validates current artifacts and creates the parent completion marker that the original extension expected but no original script wrote.
- The original publication-summary builder is included, with its old interrupted-run story removed from new-run reports. Computed statistics are unchanged; it was not executed on research predictions during this release.
- The within-extension import test now uses a temporary source-hash fixture instead of requiring a fitted parent run.

`provenance/source_files.json` records original source hashes, not a claim that operationally adapted release scripts have identical bytes. Archived result files remain byte-identical. `provenance/release_validation.json` records the CLI/table/figure readback checks.

## Not executed / remaining limits

Full data acquisition, preprocessing, generator training, classifier fitting, diagnostic replay, historical ResMLP execution, and within-person runs were inspected in code and existing records only. Full CPU/CUDA dependency installations were not repeated; their pins are environment evidence. Linux/macOS full execution and exact cross-platform numerical reproduction are unverified. No end-to-end research reproduction is claimed.

Checkpoints, raw/processed data and generated pools are excluded. A complete new run must recreate these and preserve the expected stage order. The fresh-run publication report requires historical ResMLP results as well as Transformer results. Main-sweep preflight requires complete source checkpoints and matching runtime packages. Existing saved tables can be rendered independently of all those inputs.
