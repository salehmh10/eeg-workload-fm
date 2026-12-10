# EEG workload augmentation with conditional flow matching

Research code and saved aggregate results for **Conditional Flow-Matching Augmentation for Subject-Independent EEG Workload Classification: A Controlled Evaluation**, by Reza Kazemeiny Moghaddam, Saleh Mohammadhasani, and Mohammad Bagher Shamsollahi. The manuscript is unsubmitted; no acceptance or publication DOI is claimed.

The question is whether synthetic EEG features help workload classification on a participant absent from model training. A conditional flow-matching Transformer generates EEG features from workload class, training-participant identity, and real eye features. Evaluation uses nested leave-one-subject-out (LOSO) splits and count-matched duplication and Gaussian controls.

**No reliable improvement was observed in the tested configuration.** Validation selected no augmentation in 10 of 12 folds for each classifier. This is an exploratory result on one small, previously examined cohort, not evidence that flow matching is universally ineffective.

| Main LOSO result | Real only BA | Validation-selected FM BA | Paired change, percentage points (95% CI) |
|---|---:|---:|---:|
| RBF SVM | 51.37% | 50.71% | −0.66 [−1.59, 0.00] |
| Random forest | 48.01% | 45.34% | −2.67 [−6.47, 0.00] |

These values come from `saved_results/augmentation_sweep_1to5_v1/`. Intervals are participant bootstrap intervals with 10,000 resamples, without model refitting or multiplicity adjustment. Seeds are averaged within each test participant before giving all 12 participants equal weight. Controls use the ratio selected for FM.

![Descriptive LOSO ratio curves](paper/figures/loso_ratio_curves.png)

## Three distinct studies

| Study | Ratios (synthetic / real) | Role and implementation |
|---|---|---|
| **Primary nested LOSO** | 0, 1, 2, 3, 4, 5 | `run_augmentation_sweep.py`; reuses trained Transformer checkpoints; real-only, FM, duplication, class–subject Gaussian, and class–subject–eye Gaussian |
| Historical small-ratio LOSO | 0.25, 0.5; no zero fallback | Original ResMLP in `run_stages_8_10.py`; Transformer training and historical diagnostics in `run_feature_transformer.py` |
| Supporting within-participant | 0, 0.5, 1, …, 10 | Separate residual-MLP FM; six-second and trial-grouped overlapping three-second protocols; `run_medium_sweep_10x.py` |

The historical Transformer training step is required to create the checkpoints for the primary sweep. Its configuration contains 0.25/0.5 ratios; those are **not** the primary sweep's selection grid. The corrected `--model resmlp` option in the Transformer runner is not the historical ResMLP experiment. Optional memory-model and IMF/EMD/VMD experiments are outside this release's reported scope.

## Repository layout

```text
src/                 Authored feature transforms, classifiers and generators
scripts/             Preparation, experiments, audits and figure reconstruction
configs/             Five original numerical experiment configurations
requirements/        Stage-specific recorded environment versions
saved_results/       Immutable small aggregate/fold metrics used by the paper
paper/figures/        Archived paper figures (PDF/PNG)
paper/tables/         Archived paper TSV tables
provenance/          Source hashes, upstream hashes and environment evidence
docs/                Data, full experiment commands, validation and limitations
LICENSES/            License of the fetched reference pipeline
```

Raw signals, participant feature matrices, fitted models, checkpoints, virtual environments, literature PDFs, private paths and internal review material are not distributed. Pseudonymous `sub-###` identifiers in fold summaries refer to the public OpenNeuro dataset. Full runs create ignored `data/`, `artifacts/` and `reports/` directories; figure reconstruction writes to a separate ignored directory.

## Quick start: reconstruct figures and tables from saved results

Use Python 3.12 (the recorded interpreter was 3.12.3). From the repository root, in PowerShell:

```powershell
py -3.12 -m venv .venv-figures
.\.venv-figures\Scripts\python.exe -m pip --isolated --disable-pip-version-check --no-cache-dir install -r requirements/figures.txt
.\.venv-figures\Scripts\python.exe scripts/verify_release.py
.\.venv-figures\Scripts\python.exe scripts/build_paper_figures.py --output reproduced
```

On Linux/macOS, create the environment with `python3.12 -m venv .venv-figures` and use `.venv-figures/bin/python` in the remaining commands. Cross-platform full experimental equivalence has not been established.

Inputs are the 12 explicitly listed saved metric files under `saved_results/`. Outputs are `reproduced/figures/`, `reproduced/tables/` and `reproduced/artifact_manifest.json` with hashes and runtime versions. Historical result TSVs are also retained for the manuscript's prose comparisons. **This command does not train, sample, predict, download data, or rerun the research.** It leaves the archived `paper/` files untouched. `--source-root reports` can render corresponding outputs of a completed new experimental run, provided all 12 required reports are available.

## Full reproduction: install, acquire data, then run experiments

Full execution is separate from the quick start and can be expensive. It was not repeated to prepare this release. The original experiments used two different environments, so do not merge their pins into one environment. Exact package versions were read from existing environments and run manifests; see [environment details and validation status](docs/ENVIRONMENTS.md).

1. Follow [data acquisition and preparation](docs/DATA.md) for **OpenNeuro ds007262, snapshot 1.1.0** and the hash-verified Booth 0.0.4 preprocessing dependency.
2. Follow [the complete execution sequence](docs/REPRODUCING.md) for baseline fitting, Transformer fitting, the primary ratio sweep, diagnostics, and the separate historical/within-participant analyses. Every stage lists its inputs and outputs.
3. Use [the lightweight checks](docs/VALIDATION.md) to check the release before starting long jobs.

The central commands, after data preparation and environment setup, are:

```powershell
# $Prep and $Train are the interpreter paths defined in docs/REPRODUCING.md.
& $Prep scripts/run_stages_6_7.py --workers 3
& $Train scripts/run_feature_transformer.py --device cuda
& $Train scripts/run_augmentation_sweep.py --device cuda --check-only
& $Train scripts/run_augmentation_sweep.py --device cuda
& $Train scripts/audit_augmentation_sweep.py
```

The first command also creates the frozen classifier hyperparameters required by the Transformer runner. `--check-only` requires completed checkpoints and checks their provenance; it is not a fresh-clone smoke test. Training and sweep runners resume compatible completed work and reject changed inputs/configurations. Do not disable those checks or mix smoke artifacts with research runs.

## Method and interpretation boundaries

The paired cohort has 704 six-second windows from 12 participants: 78 tutorial/practice, 308 low-workload and 318 high-workload. Labels are task-condition proxies; tutorial is not rest. The highest nominal difficulty band (6.0–6.9) is excluded. Each row contains 153 EEG and 22 eye predictors. The Transformer generates 138 EEG columns and reconstructs 15 deterministic spectral ratios; the anchor's eye features remain real and unchanged. A ratio of five adds 5N synthetic rows to N real rows, yielding 6N training rows.

Each outer fold leaves one participant out. A seed-42 cyclic split assigns nine inner-training and two inner-validation participants. A trial-grouped holdout within the nine chooses the generator epoch count; final fitting uses the 11 non-test participants. Generator/augmentation seeds are 11, 22 and 33. Classifier hyperparameters are selected on real-only inner validation and then frozen across arms and ratios. All classifier validation and test rows remain real.

Upstream processing includes offline filtering and each participant's unlabeled 60-second pre-main calibration, including the held-out participant. This is not calibration-free or online deployment. The cohort is small and has been examined previously; LOSO training sets overlap. The Gaussian controls match counts and anchors but do not reconstruct the Transformer's deterministic ratios. Numerical ratio consistency is therefore partly imposed by construction.

Diagnostics use the historical inner generators. Small eye-shuffle changes do not establish complete neglect of eye information or explain causally why utility is limited. The 72 C2ST AUCs reuse participants, and their near-chance mean conceals strongly subchance and superchance values. No generated-to-training EEG distance below 10^-6 was observed; this check excludes only near-exact copies in transformed feature space, not broader memorization. The within-person/LOSO comparison is descriptive because the protocols, architectures and classifier pipelines differ.

## Compute, reproducibility and licensing

The recorded Transformer environment used an NVIDIA GeForce RTX 3070 Laptop GPU and Python 3.12.3. A recorded 20-epoch benchmark took 9.78 seconds for 140 updates; sampling 128 vectors with 32 Euler steps took 1.10 seconds, with 956.84 MiB peak PyTorch allocation. These are narrow benchmark measurements, **not end-to-end runtime promises**. Full historical timing extrapolations are not used as measured runtime. See `provenance/transformer_benchmark.json` for the original measurement and exclusions.

Reconstructing saved figures does not establish that a fresh full run will reproduce all numerical results. Raw data and checkpoints are absent; upstream dependencies must be obtained; original runs span different software versions; floating-point, platform and GPU differences can affect outputs. [Validation](docs/VALIDATION.md) distinguishes executed checks from code-only review and records the release-only portability changes.

Authored code is [MIT licensed](LICENSE), as selected by the project owner. Dataset snapshot 1.1.0 declares [CC0 in its primary metadata](https://raw.githubusercontent.com/OpenNeuroDatasets/ds007262/1.1.0/dataset_description.json). The separately fetched Booth pipeline is also CC0; its license is retained in `LICENSES/`. Dependencies keep their own licenses; see [third-party notices](docs/THIRD_PARTY.md). Citation metadata is in [CITATION.cff](CITATION.cff). The dataset DOI belongs to the dataset, not this manuscript or software.
