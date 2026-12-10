# Full experiment sequence

These commands **train models and evaluate research data**. They are provided for future full reproduction and were not executed during release preparation. Start from the repository root after [data preparation](DATA.md). Commands use PowerShell interpreter variables to preserve the original environment split:

```powershell
$Prep = '.\.venv-prep\Scripts\python.exe'
$Train = '.\.venv-experiments\Scripts\python.exe'
$Historical = '.\.venv-historical\Scripts\python.exe'
```

On POSIX systems substitute the corresponding `.venv-*/bin/python` executables. Original full runs were on Windows; complete Linux/macOS equivalence remains untested.

## Baselines and frozen classifier settings

```powershell
& $Prep scripts/run_stages_6_7.py --workers 3
& $Prep scripts/summarize_stages_6_7.py
```

Inputs: processed six-second feature table/schema, `data/splits/nested_loso_v1.json`, and `configs/stages_6_7_v1.json`. Outputs: `artifacts/stages_6_7_v1/` and `reports/stages_6_7/`. This runs EEG, eye and fused real-only baselines plus historical duplication/Gaussian controls. Each fold's `inner_selection_frozen.json` is required downstream. Classifier seed and split seed are 42. The SVM/RF grids remain as stored in the configuration.

## Transformer fitting, historical 0.25/0.5 results and diagnostics

```powershell
& $Train scripts/run_feature_transformer.py --device cuda
```

Inputs: the same processed dataset/splits, frozen baseline classifier settings, `configs/feature_transformer_v1.json`. Outputs: `artifacts/feature_transformer_v1_transformer/` (inner/outer checkpoints and predictions) and `reports/feature_transformer_v1_transformer/` (historical results, training, diagnostics and validation).

The generator is fit for epoch selection, inner augmentation and outer refitting in each fold/seed (108 fits total). The selected epoch counts in the archived study range from 45 to 140; the configured maximum is 300. This step's augmentation ratios are 0.25/0.5. Its completed checkpoints feed the primary sweep below. Seeds are 11/22/33; early-stop trial partitions use `42000 + fold_index`, with zero-based fold order from the split manifest.

The runner performs the diagnostics and calls its summarizer. To audit/rebuild those reports from completed run artifacts:

```powershell
& $Train scripts/summarize_feature_transformer.py --run artifacts/feature_transformer_v1_transformer
```

**This summarizer replays trained classifiers and generation checks. It is not the lightweight saved-table figure command.** It requires data and trusted local checkpoints. Diagnostics include joint MMD, within-class/participant eye shuffling, held-participant C2ST, ratio identities and nearest-neighbor copying checks. They describe the historical inner generators and were reused in the paper, not recomputed as a new diagnostic study for the main sweep.

## Primary nested LOSO 0–5x sweep

```powershell
& $Train scripts/run_augmentation_sweep.py --device cuda --check-only
& $Train scripts/run_augmentation_sweep.py --device cuda
& $Train scripts/audit_augmentation_sweep.py
```

Inputs: completed Transformer run above, original processed data and classifier settings. Outputs: `artifacts/augmentation_sweep_1to5_v1/`, `reports/augmentation_sweep_1to5_v1/`. `--check-only` verifies source signatures, checkpoints and counts without sampling or fitting, but needs those prerequisites. The full sweep samples larger pools and fits downstream classifiers; it does not train a new generator.

Ratios 1–5 are the `RATIOS` constant in the runner; the real baseline supplies ratio zero. Seeds are 11/22/33. Larger ratios are nested prefixes of a common 5N pool, with each N-row block containing every training anchor once. Inner validation selects the FM ratio by mean participant BA, then macro-F1, then smaller ratio. Controls use that same ratio. Fixed outer-test curves are descriptive, not used for ratio selection. Paired main-sweep intervals use 10,000 bootstrap resamples; no main-sweep p-values are generated.

## Separate historical original ResMLP

```powershell
& $Historical scripts/run_stages_8_10.py --workers 3
& $Historical scripts/summarize_stages_8_10.py
```

Inputs: prepared features, stage6/7 artifacts and `configs/stages_8_10_v1.json`. Outputs: `artifacts/stages_8_10_v1/`, `reports/stages_8_10/`. This is the original historical 0.25/0.5 comparison, with its original feature objective and ratio inconsistency. It is not the corrected `run_feature_transformer.py --model resmlp` option. The original CPU environment is recorded separately.

## Separate within-participant 0–10x support study

```powershell
& $Train scripts/prepare_within_subject_data.py
& $Train scripts/run_within_subject.py --jobs 2
& $Train scripts/run_within_medium_fm.py --phase prepare
& $Train scripts/run_within_medium_fm.py --phase train
& $Train scripts/run_within_medium_fm.py --phase evaluate --jobs 2
& $Train scripts/audit_within_medium_fm.py
& $Train scripts/report_within_medium_fm.py
& $Train scripts/finalize_within_parent.py
& $Train scripts/run_medium_sweep_10x.py --phase preflight
& $Train scripts/run_medium_sweep_10x.py --phase all --jobs 2
```

The first command derives overlapping three-second windows (1.5-second step) from the eligible parent trials, writing `data/processed/workload_3class_eeg_eye_3s_within_v1.tsv`. The baseline runner writes `artifacts/within_subject_v1/` and `reports/within_subject_v1/`; it includes a window-split diagnostic protocol, while FM uses only the two trial-separated protocols `six_seconds_trial80` and `overlap3_seconds_trial80`.

The medium FM uses a separate FiLM residual MLP, seeds 11/22/33, and the configuration's inner holdout seed 20261209. Parent outputs are `artifacts/within_medium_fm_v1/` and `reports/within_medium_fm_v1/`, initially covering ratios 0/.5/1/2/3. A release-only finalizer verifies completed outputs and passing independent/selection audits before writing the completion marker required by the original extension code. It never copies the original run's marker or recomputes metrics.

The extension reads the parent checkpoints and preserves its 3N prefix while adding blocks through 10N. It writes `artifacts/within_medium_fm_10x_v1/` and `reports/within_medium_fm_10x_v1/`. `--phase preflight` only checks prerequisites; `--phase all` performs generation, classical evaluation and reporting, without retraining generators. The paper's six selected-FM-versus-real comparisons have a separate Holm correction family; they must not be pooled with primary LOSO intervals.

## Rebuild figures after all full runs

```powershell
& $Train scripts/build_feature_transformer_report.py
& $Train scripts/build_paper_figures.py --source-root reports --output reproduced-new-run
```

The first command builds the publication summaries `final_results.json` and `per_class_recall.tsv` from completed Transformer fold records and predictions. It also reads `reports/stages_8_10/selected_per_subject.tsv`, so the historical original ResMLP run must be complete first. It aggregates stored predictions and computes the original report statistics; it does not refit models. The second command reads the 12 completed source reports. No archived summaries should be substituted for missing fresh-run reports. These full-run reporting paths were inspected and their help/import interfaces checked, but not rerun on research data during release preparation.
