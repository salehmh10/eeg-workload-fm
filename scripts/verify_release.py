"""Check archived source integrity and configuration without model fitting or data."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    manifest = json.loads((ROOT/'provenance/source_files.json').read_text())
    verified = 0
    for item in manifest['copied_files']:
        if item['release'].startswith(('saved_results/', 'paper/')):
            actual = hashlib.sha256((ROOT/item['release']).read_bytes()).hexdigest()
            if actual != item['sha256']:
                raise ValueError('Archived result changed: '+item['release'])
            verified += 1
    config = json.loads((ROOT/'configs/feature_transformer_v1.json').read_text())
    assert config['seeds'] == [11,22,33]
    assert config['ratios'] == [.25,.5]
    assert config['architecture']['eeg_dim'] == 138
    assert config['architecture']['eye_dim'] == 22
    with (ROOT/'saved_results/augmentation_sweep_1to5_v1/selected_summary.tsv').open(newline='') as f:
        rows = list(csv.DictReader(f,delimiter='\t'))
    expected = {('svm_rbf','real'):51.37,('svm_rbf','transformer'):50.71,
                ('random_forest','real'):48.01,('random_forest','transformer'):45.34}
    for (model,arm), percent in expected.items():
        row = next(r for r in rows if r['model']==model and r['arm']==arm)
        assert round(100*float(row['balanced_accuracy_mean']),2) == percent
    print(json.dumps({'status':'PASS','archived_files_verified':verified,
                      'main_result_rounding_checked':True,'raw_data_required':False,
                      'training_or_sampling':False},indent=2))

if __name__ == '__main__':
    main()
