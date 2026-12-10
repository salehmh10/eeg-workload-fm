"""Versioned adapters for ds007262 1.1.0; the archived source stays unchanged.

Changes: trust BrainVision/FIF units, reject gross pupil diameter errors,
and serialize features using significant digits instead of decimal places.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/vendor/booth_004/analysis_pipeline'))
PUPIL_MAX_NATIVE = 1000.0


def declared_volts(data, **_kwargs):
    """MNE already converts the declared microvolts to volts on reading.

    An amplitude heuristic before high-pass filtering mistakes slow drift for
    a million-fold unit error. This adapter is specific to dataset 1.1.0.
    """
    return data, {
        'input_unit_inferred':'V', 'unit_source':'MNE_from_declared_BrainVision_or_FIF_units',
        'scale_factor_to_volts':1.0, 'scale_applied':False,
        'demeaned_p95_abs_input':None, 'demeaned_p95_abs_output_volts':None,
    }


def precise_float(value, decimals=6):
    if value is None or not np.isfinite(value):
        return 'n/a'
    return format(float(value), '.17g')


def install_pupil_guard(module):
    original = module._load_pupil_matrix

    def load_guarded(path, sidecar):
        matrix, series, metadata = original(path, sidecar)
        size = series['pupil_size']
        invalid = ~np.isfinite(size) | (size <= 0) | (size > PUPIL_MAX_NATIVE)
        # Fixed, deliberately broad native-unit bound, NOT a physiological mm
        # threshold and NOT estimated from held-out observations or labels.
        series['pupil_size'] = size.copy()
        series['confidence'] = series['confidence'].copy()
        series['pupil_size'][invalid] = np.nan
        series['confidence'][invalid] = 0.0
        print(json.dumps({'pupil_guard':Path(path).name, 'invalid_samples':int(invalid.sum()),
                          'total':int(size.size), 'upper_native_units':PUPIL_MAX_NATIVE}), flush=True)
        return matrix, series, metadata

    module._load_pupil_matrix = load_guarded


def main():
    import argparse
    allowed = {'stage2_preprocess','stage3_epoch_trials','stage4_extract_features','stage5_build_fused_table'}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=sorted(allowed))
    args, remaining = parser.parse_known_args()
    module_name = args.stage
    sys.argv = [sys.argv[0], *remaining]
    module = importlib.import_module(module_name)
    if hasattr(module, 'ensure_eeg_data_in_volts'):
        module.ensure_eeg_data_in_volts = declared_volts
    if module_name == 'stage2_preprocess':
        install_pupil_guard(module)
    if module_name == 'stage4_extract_features':
        module._format_float = precise_float
    module.main()


if __name__ == '__main__':
    main()
