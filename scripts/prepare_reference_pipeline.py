"""Prepare and run only the data stages of the archived Booth pipeline.

Raw data and reference_code are read-only inputs. Training stages are disabled.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import yaml

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'reference_code/Arithmetic_Workload_Estimation-0.0.4/LMBooth-Arithmetic_Workload_Estimation-a26b91d'
VENDOR = ROOT / 'src/vendor/booth_004'
RUN = ROOT / 'artifacts/reference_preprocessing_v1'
REPORT = ROOT / 'reports/stages_3_5'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def prepare() -> dict:
    REPORT.mkdir(parents=True, exist_ok=True)
    sources = sorted(p for p in REFERENCE.rglob('*') if p.is_file())
    if not VENDOR.exists():
        shutil.copytree(REFERENCE, VENDOR)
    source_hashes = {str(p.relative_to(REFERENCE)).replace('\\', '/'): sha256(p) for p in sources}
    copied_hashes = {key: sha256(VENDOR / key) for key in source_hashes}
    if source_hashes != copied_hashes:
        raise RuntimeError('The working source differs from the archived source; audit before proceeding.')
    raw_manifest = REPORT / 'raw_inventory_sha256.json'
    if not raw_manifest.exists():
        inventory = []
        for path in sorted((ROOT / 'data/raw').rglob('*')):
            if path.is_file():
                inventory.append({'path':path.relative_to(ROOT).as_posix(), 'bytes':path.stat().st_size, 'sha256':sha256(path)})
        write_json(raw_manifest, {'created_utc':datetime.now(timezone.utc).isoformat(), 'files':inventory})
    write_json(REPORT / 'reference_provenance.json', {
        'release':'0.0.4', 'commit_prefix':'a26b91d', 'source_files_sha256':source_hashes,
        'working_files_sha256':copied_hashes, 'reference_code_modified':False,
        'dataset_description':json.loads((ROOT / 'data/raw/dataset_description.json').read_text(encoding='utf-8')),
        'python':sys.version, 'packages':{name:importlib.metadata.version(name) for name in
            ['numpy','scipy','pandas','scikit-learn','mne','matplotlib','PyYAML']},
    })
    config = yaml.safe_load((REFERENCE / 'analysis_pipeline/config/pipeline_unified_classic_nn_baseline_preproc.yaml').read_text(encoding='utf-8'))
    config['paths'] = {'bids_root':str(ROOT / 'data/raw'), 'python_executable':sys.executable}
    config['outputs'] = {'root':str(RUN), 'clean_start':False}
    config['stages'] = {name:name in {'stage0','stage1','stage2','stage3','stage4','stage5'} for name in config['stages']}
    for i in range(6):
        config['stage_args'][f'stage{i}']['task'] = 'arithmetic'
    config['stage_args']['stage3']['cleaned_root'] = str(RUN / 'derivatives/cleaned')
    config['stage_args']['stage4']['cleaned_root'] = str(RUN / 'derivatives/cleaned')
    config['stage_args']['stage4']['preprocess_summary_json'] = str(RUN / 'reports/preprocess_summary.json')
    config['stage_args']['stage5']['modalities'] = ['eeg','pupil']
    config['stage_args']['stage5']['qc_summary_json'] = str(RUN / 'reports/qc_dataset_summary.json')
    return config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['audit','features','prepare'], default='prepare')
    args = parser.parse_args()
    config = prepare()
    if args.phase == 'features':
        qc = json.loads((RUN / 'reports/qc_dataset_summary.json').read_text(encoding='utf-8'))
        subjects = sorted(set(qc['subjects_carried_forward_after_qc']))
        if not subjects:
            raise RuntimeError('QC retained no subjects.')
        for stage in ['stage2','stage3','stage4','stage5']:
            config['stage_args'][stage]['subjects'] = subjects
    config['reports']['run_manifest'] = '{reports_dir}/run_manifest_' + args.phase + '.json'
    config_path = ROOT / 'configs' / f'reference_{args.phase}_v1.yaml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding='utf-8')
    if args.phase == 'prepare':
        print(config_path)
        return
    stages = ['stage0','stage1'] if args.phase == 'audit' else ['stage2','stage3','stage4','stage5']
    command = [sys.executable, '-u', str(VENDOR / 'analysis_pipeline/run_pipeline.py'), '--config', str(config_path), '--only', *stages]
    environment = dict(os.environ, PYTHONUTF8='1', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg',
                       OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
    print('RUN', ' '.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


if __name__ == '__main__':
    main()
