# Recorded environments

Python 3.12.3 was recorded for every original run. These files preserve observed versions, not inferred minimum compatible versions. Existing CPU and CUDA environments differ. Do not install all requirement files into one environment.

| Purpose | Environment file | Additional PyTorch installation |
|---|---|---|
| Saved figure reconstruction | `requirements/figures.txt` | None |
| Raw preprocessing, real-only baselines and historical controls | `requirements/preprocessing-recorded.txt` | None |
| Historical ResMLP only | `requirements/historical-resmlp-recorded.txt` | Includes `torch==2.15.0+cpu`; use the official CPU wheel index |
| Transformer, primary sweep, within-participant experiments | `requirements/experiments-recorded.txt` | `torch==2.11.0+cu128` from the official cu128 wheel index |

The first two original lock files were copied unchanged. The CUDA requirement file contains the relevant installed packages, rather than unrelated packages from the original shared environment. Its core six versions agree with the original run manifest. It is a direct dependency specification, not a fully resolved transitive lock.

Observed experiment versions: NumPy 2.5.2, pandas 2.3.3, SciPy 1.18.1, scikit-learn 1.9.0, joblib 1.6.0, PyTorch 2.11.0+cu128. Observed preprocessing versions: NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, MNE 1.13.2. The Transformer regenerates its real-only controls in its own environment while reusing the baseline-selected classifier settings.

PowerShell setup, from repository root:

```powershell
py -3.12 -m venv .venv-prep
.\.venv-prep\Scripts\python.exe -m pip install -r requirements/preprocessing-recorded.txt

py -3.12 -m venv .venv-experiments
.\.venv-experiments\Scripts\python.exe -m pip install -r requirements/experiments-recorded.txt
.\.venv-experiments\Scripts\python.exe -m pip install "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128

# Optional: only for the historical original ResMLP.
py -3.12 -m venv .venv-historical
.\.venv-historical\Scripts\python.exe -m pip install -r requirements/historical-resmlp-recorded.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The official cu128 index was checked to contain the Python 3.12 Windows wheel for the recorded Torch version. This does not establish that every historical wheel remains available for every operating system. A compatible NVIDIA driver is required by the CUDA workflows. The main Transformer can accept `--device cpu`, but that would be a different runtime from the reported CUDA run; the within-person generator explicitly requires CUDA.

The 0–5x runner requires its six-package runtime signature to match the source Transformer run exactly. Use one environment for both. New runs generate local provenance; archived manifests with another machine's absolute paths should not be transplanted. Publication includes no pickled models or checkpoints.

See [VALIDATION.md](VALIDATION.md) for clean-install results and checks actually executed. Package availability or portability failures should be reported explicitly, rather than silently substituting versions and calling the output an exact reproduction.

`requirements/figures-validated-lock.txt` records all packages resolved in the clean Windows figure environment. Installing this file instead of `requirements/figures.txt` pins its transitive dependencies as well. Both describe the same validated installation; PDF bytes can differ from the original environment even when the saved numerical values and PNG images agree.
