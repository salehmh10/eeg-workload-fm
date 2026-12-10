"""Validate a newly completed within-person parent run before its 10x extension.

No training, sampling, prediction, or metric recomputation. This replaces the
original manually prepared completion marker with checks of generated records.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    run = ROOT / 'artifacts/within_medium_fm_v1'
    report = ROOT / 'reports/within_medium_fm_v1'
    frozen = read(run / 'frozen_manifest.json')
    results = read(report / 'results.json')
    audit = read(report / 'independent_audit.json')
    selection = read(report / 'selection_audit.json')
    if results['status'] != 'complete' or audit['status'] != 'PASS' or selection['status'] != 'PASS':
        raise ValueError('Run or audit is incomplete')
    plans = frozen['plans']
    identities = {(p['protocol'], p['participant_id']) for p in plans}
    if len(plans) != 24 or len(identities) != 24 or audit['participant_protocols'] != len(plans):
        raise ValueError('Expected 24 independently audited participant/protocol plans')
    checked = [run / 'frozen_manifest.json', report / 'results.json',
               report / 'independent_audit.json', report / 'selection_audit.json']
    for path, digest in frozen['hashes'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError('Frozen input changed: ' + path)
    for plan in plans:
        folder = run / plan['protocol'] / plan['participant_id']
        generation = read(folder / 'generation_complete.json')
        if generation['status'] != 'complete' or len(generation['records']) != 6:
            raise ValueError('Incomplete generation plan')
        checked.append(folder / 'generation_complete.json')
        for name, digest in generation['hashes'].items():
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
                raise ValueError('Generated artifact changed: ' + name)
        for phase in ('inner', 'outer'):
            completed = folder / phase / 'classification_complete.json'
            record = read(completed)
            if record['status'] != 'complete' or len(record['records']) != 111:
                raise ValueError('Incomplete classifier phase')
            if (record['protocol'], record['participant_id'], record['phase']) != (plan['protocol'], plan['participant_id'], phase):
                raise ValueError('Classifier phase identity mismatch')
            for name, digest in record['hashes'].items():
                if hashlib.sha256((folder / phase / name).read_bytes()).hexdigest() != digest:
                    raise ValueError('Classifier/preprocessor artifact changed: ' + name)
            checked.append(completed)
    marker = {'status': 'complete', 'generator_participant_protocol_plans': len(plans),
              'independent_audit': 'PASS', 'exact_ratio_selection_audit': 'PASS',
              'created_by': 'scripts/finalize_within_parent.py',
              'verified_files': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in checked}}
    if not args.check_only:
        (run / 'completion.json').write_text(json.dumps(marker, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'PASS', 'plans': len(plans), 'marker_written': not args.check_only}))

if __name__ == '__main__':
    main()
