"""Replay the archived data commands with explicit, audited data adapters."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from prepare_reference_pipeline import ROOT, REPORT, RUN, prepare, sha256, write_json

ADAPTED = ROOT / 'artifacts/adapted_preprocessing_v1'


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare()  # Verify the immutable source and record runtime provenance.
    desc = json.loads((ROOT / 'data/raw/dataset_description.json').read_text(encoding='utf-8'))
    if '1.1.0' not in str(desc):
        raise RuntimeError('These unit adapters require dataset snapshot 1.1.0.')
    (ADAPTED / 'reports/run_logs').mkdir(parents=True, exist_ok=True)
    for name in ['trial_table_bids_arithmetic.tsv','trial_table_bids_arithmetic_summary.json',
                 'qc_subject_table.tsv','qc_dataset_summary.json']:
        shutil.copy2(RUN / 'reports' / name, ADAPTED / 'reports' / name)
    source = json.loads((RUN / 'reports/run_manifest_features.json').read_text(encoding='utf-8'))
    manifest = {'pipeline':'adapted_v1', 'training_enabled':False, 'source_manifest':str(RUN / 'reports/run_manifest_features.json'),
                'adapters':{'eeg_units':'trust MNE-declared units; no amplitude-based rescaling',
                            'pupil_valid_native_range':'0 < diameter <= 1000; invalid confidence set to zero before existing interpolation',
                            'feature_serialization':'17 significant digits'}, 'steps':[]}
    env = dict(os.environ, PYTHONUTF8='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',
               MPLBACKEND='Agg',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
    for step in source['steps']:
        stage = step['stage']
        if stage not in {'stage2','stage3','stage4','stage5'}:
            raise RuntimeError('Refusing a training command.')
        module = Path(step['command'][1]).stem
        args = [part.replace(str(RUN), str(ADAPTED)) for part in step['command'][2:]]
        cmd = [sys.executable,'-B','-X','utf8','-u',str(ROOT / 'scripts/adapted_stage.py'),module,*args]
        print('START',stage,flush=True)
        started=time.monotonic()
        log_path=ADAPTED / 'reports/run_logs' / f'{stage}.log'
        with log_path.open('w',encoding='utf-8') as log:
            result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        record={'stage':stage,'command':cmd,'returncode':result.returncode,'seconds':time.monotonic()-started,'log':str(log_path)}
        manifest['steps'].append(record)
        write_json(ADAPTED / 'reports/run_manifest.json',manifest)
        if result.returncode:
            raise RuntimeError(f'{stage} failed; see {log_path}')
        if stage=='stage2':
            summary=json.loads((ADAPTED / 'reports/preprocess_summary.json').read_text())
            if summary['status_counts']['any_error']:
                raise RuntimeError('Preprocessing reported per-subject errors despite process success.')
        print('DONE',stage,round(record['seconds'],1),'seconds',flush=True)
    manifest['status']='success'
    manifest['script_sha256']={p.name:sha256(p) for p in [Path(__file__),ROOT/'scripts/adapted_stage.py']}
    write_json(ADAPTED / 'reports/run_manifest.json',manifest)


if __name__=='__main__':
    main()
