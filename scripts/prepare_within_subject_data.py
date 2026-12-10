"""Extract overlapping 3 s EEG/eye features without altering the 6 s dataset."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from prepare_reference_pipeline import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'artifacts/adapted_preprocessing_v1'
DEST = ROOT / 'artifacts/within_subject_v1/segmentation_3s'
OUTPUT = ROOT / 'data/processed/workload_3class_eeg_eye_3s_within_v1.tsv'


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    schema_path = ROOT / 'data/processed/feature_schema_v1.json'
    schema = json.loads(schema_path.read_text(encoding='utf-8'))
    original = ROOT / schema['dataset_path']
    assert sha256(original) == schema['dataset_sha256']
    base = pd.read_csv(original, sep='\t')
    source_manifest = json.loads((SOURCE / 'reports/run_manifest.json').read_text(encoding='utf-8'))
    DEST.mkdir(parents=True, exist_ok=True)
    record_path = DEST / 'manifest.json'
    config = {'source_dataset_sha256': sha256(original), 'schema_sha256': sha256(schema_path),
              'script_sha256': sha256(Path(__file__)), 'window_s': 3., 'step_s': 1.5,
              'parent_policy': 'Only the 704 eligible 6s parent trials; apply subwindow QC.',
              'modalities_used_for_models': ['eeg', 'eye']}
    record = json.loads(record_path.read_text()) if record_path.exists() else {'config': config, 'steps': []}
    assert record['config'] == config, 'Existing extraction configuration changed.'
    if record.get('status') == 'complete':
        assert sha256(OUTPUT) == record['dataset_sha256']
        print('RESUME complete', record['rows'], flush=True)
        return
    for name in ['reports', 'features', 'derivatives/epochs']:
        (DEST / name).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUTF8='1', PYTHONUNBUFFERED='1', MPLBACKEND='Agg',
               OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
    for item in source_manifest['steps']:
        stage = item['stage']
        if stage not in ['stage3', 'stage4']:
            continue
        if any(s['stage'] == stage and s['returncode'] == 0 for s in record['steps']):
            continue
        old = item['command']
        module = 'stage3_epoch_trials' if stage == 'stage3' else 'stage4_extract_features'
        args = old[old.index(module) + 1:]
        # Replace output paths individually; cleaned input and calibration stay unchanged.
        output_flags = ['--out-root', '--manifest-out', '--summary-json', '--drop-log-out',
                        '--participant-sample-summary-csv', '--fig-dir', '--out-dir', '--epoch-manifest']
        for flag in output_flags:
            if flag in args:
                i = args.index(flag) + 1
                old_path = Path(args[i])
                args[i] = str(DEST / old_path.relative_to(SOURCE))
        i = args.index('--subjects')
        args = args[:i] + ['--subjects', *schema['subjects']]
        if stage == 'stage3':
            args += ['--sliding-window-s', '3', '--sliding-step-s', '1.5', '--allow-overlap']
        command = [sys.executable, '-X', 'utf8', '-u', str(ROOT / 'scripts/adapted_stage.py'), module, *args]
        print('START', stage, flush=True)
        start = time.perf_counter()
        log_path = DEST / 'reports' / (stage + '.log')
        with log_path.open('w', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        record['steps'].append({'stage': stage, 'command': command, 'seconds': time.perf_counter()-start,
                                'returncode': result.returncode, 'log': str(log_path)})
        write_json(record_path, record)
        if result.returncode:
            raise RuntimeError('Extraction failed; see ' + str(log_path))
        print('DONE', stage, round(time.perf_counter()-start, 1), flush=True)
    eeg = pd.read_csv(DEST / 'features/features_eeg.tsv', sep='\t')
    eye = pd.read_csv(DEST / 'features/features_pupil.tsv', sep='\t')
    epochs = pd.read_csv(DEST / 'reports/epoch_manifest.tsv', sep='\t')
    ec = schema['features']['eeg']; oc = schema['features']['eye']
    assert not eeg.epoch_id.duplicated().any() and not eye.epoch_id.duplicated().any()
    merged = eeg.merge(eye[['epoch_id', *oc]], on='epoch_id', validate='one_to_one')
    parents = base[['sample_id', 'participant_id', 'trial_id', 'class_id', 'class_label',
                    'difficulty_bin', 'calibration_start_s', 'calibration_end_s']].rename(columns={'sample_id':'parent_sample_id'})
    data = merged.merge(parents, on=['participant_id', 'trial_id'], validate='many_to_one')
    data['sample_id'] = data.epoch_id + '_3s'
    data['calibration_overlap'] = (data.epoch_start_s < data.calibration_end_s) & (data.epoch_end_s > data.calibration_start_s)
    data['calibration_guard_overlap'] = (data.epoch_start_s < data.calibration_end_s+2) & (data.epoch_end_s > data.calibration_start_s-2)
    cols = [*schema['metadata_never_predictors'], 'parent_sample_id', 'segment_index', *ec, *oc]
    data = data[cols].sort_values(['participant_id', 'epoch_start_s', 'segment_index']).reset_index(drop=True)
    assert data.sample_id.is_unique and data.epoch_duration_s.eq(3).all()
    assert data.groupby('parent_sample_id').size().between(1,3).all()
    assert np.isfinite(data[ec+oc].to_numpy()).all()
    selected = epochs.set_index('epoch_id').loc[data.epoch_id]
    assert selected.eeg_keep.all() and selected.pupil_keep.all()
    assert selected.eeg_samples.eq(750).all() and selected.pupil_samples.eq(300).all()
    assert set(data.parent_sample_id) <= set(base.sample_id)
    data.to_csv(OUTPUT, sep='\t', index=False, float_format='%.17g')
    record.update(status='complete', rows=len(data), parents=int(data.parent_sample_id.nunique()),
                  subject_count=int(data.participant_id.nunique()),
                  class_counts={str(k):int(v) for k,v in data.class_id.value_counts().sort_index().items()},
                  subwindows_per_parent={str(k):int(v) for k,v in data.groupby('parent_sample_id').size().value_counts().sort_index().items()},
                  dataset=str(OUTPUT), dataset_sha256=sha256(OUTPUT),
                  feature_count=len(ec+oc), original_dataset_unchanged=sha256(original)==schema['dataset_sha256'])
    write_json(record_path, record)
    print(json.dumps({k:v for k,v in record.items() if k not in ['steps','config']}, indent=2))


if __name__ == '__main__':
    main()
