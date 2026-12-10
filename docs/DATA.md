# Data and preprocessing

Use [OpenNeuro ds007262, snapshot 1.1.0](https://openneuro.org/datasets/ds007262/versions/1.1.0), titled *Cognitive Workload 8-level arithmetic*. Its [versioned dataset description](https://raw.githubusercontent.com/OpenNeuroDatasets/ds007262/1.1.0/dataset_description.json) names Matthew Barras and Liam Booth, declares CC0, and gives dataset DOI [10.18112/openneuro.ds007262.v1.1.0](https://doi.org/10.18112/openneuro.ds007262.v1.1.0). This DOI is not a publication identifier for the accompanying manuscript.

No raw or processed participant data are included here. Download snapshot **1.1.0**, not the current draft or a newer release. The snapshot page's download option can be used to obtain all files. Put the BIDS dataset root directly at `data/raw/`, so that `data/raw/dataset_description.json` and the `sub-*` directories exist; avoid an extra nested dataset directory.

An alternative, for a system with Git, git-annex and DataLad already installed, is:

```sh
datalad install -s https://github.com/OpenNeuroDatasets/ds007262.git data/raw
git -C data/raw checkout 1.1.0
datalad -C data/raw get .
```

OpenNeuro snapshots are Git tags, and large files require annex retrieval; an ordinary clone or GitHub ZIP alone is insufficient. See [OpenNeuro Git documentation](https://docs.openneuro.org/git) and the [DataLad OpenNeuro guide](https://handbook.datalad.org/). These acquisition commands were checked against the upstream mechanism but the full dataset was **not downloaded again** during release preparation. Installation and platform-specific setup of git-annex/DataLad are outside the Python experiment environment. Use the snapshot-page download on systems where that tooling is unavailable.

Fetch the exact upstream code independently of the data:

```powershell
python scripts/fetch_reference.py
python scripts/fetch_reference.py --check-only
```

This downloads only [Booth's public 0.0.4 code](https://github.com/LMBooth/Arithmetic_Workload_Estimation/releases/tag/0.0.4), pinned to commit `a26b91d6a212a49d78affc2e58253924097d8768`. All 30 files are checked against the original experiment's SHA-256 values before use. Both immutable reference and working copies are created in ignored directories because the original preparation/audit code compares them. No third-party code is executed by this fetch step. The source is CC0; its retained license and provenance are in `LICENSES/` and `provenance/booth_004_files.json`.

Then use the preprocessing environment from [ENVIRONMENTS.md](ENVIRONMENTS.md):

```powershell
$Prep = '.\.venv-prep\Scripts\python.exe'
& $Prep scripts/prepare_reference_pipeline.py --phase audit
& $Prep scripts/prepare_reference_pipeline.py --phase features
& $Prep scripts/run_adapted_pipeline.py
& $Prep scripts/finalize_stages_3_5.py
```

| Stage | Input | Output |
|---|---|---|
| Reference audit | `data/raw/`, fetched reference code | `artifacts/reference_preprocessing_v1/reports/` trial table and QC |
| Reference features | Above QC and raw data | `artifacts/reference_preprocessing_v1/` cleaned recordings, epochs, features and replay manifest |
| Adapted pipeline | Reference commands, raw data | `artifacts/adapted_preprocessing_v1/` with the audited unit/pupil/serialization adapters |
| Finalize | Adapted outputs, reference outputs, raw inventory | `data/processed/workload_3class_eeg_eye_v1.tsv`, `feature_schema_v1.json`, `data/splits/nested_loso_v1.json`, `reports/stages_3_5/` audits |

The first reference run is deliberately retained because its generated command manifest drives the adapted replay. The adapters trust MNE-declared EEG units, reject gross pupil-size errors with a fixed native-unit bound, and serialize features at 17 significant digits. The finalizer checks raw hashes, reference equality, finite aligned predictors, class mapping and deterministic splits. Generated reference YAMLs contain local paths and are ignored by Git.

The target contract is 704 aligned six-second windows, 12 participants, 153 EEG predictors and 22 eye predictors, with classes tutorial=78, low=308 and high=318. EEG uses 19 channels at 250 Hz; eye data are resampled to 100 Hz. Quality flags and participant IDs are not classifier inputs. Per-participant offline calibration is retained; see the README's limitations. Dataset size, download time and full preprocessing time are not asserted here because they were not independently measured for this release.
