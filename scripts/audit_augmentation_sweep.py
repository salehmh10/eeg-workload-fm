"""Read-only independent audit of saved 1..5x augmentation and real-only tests."""
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import joblib
import numpy as np
import pandas as pd
from classic_experiments import subject_mean_metrics
from prepare_reference_pipeline import sha256
from run_stages_6_7 import load_inputs
from run_augmentation_sweep import SOURCE, ARMS, METRICS, read_json, nested_anchors, select_ratios
from run_feature_transformer import write_json


def audit(run):
    manifest = read_json(run / 'run_manifest.json')
    for name, digest in manifest['frozen']['signature'].items():
        assert sha256(Path(name)) == digest, name
    classic, _, splits, data = load_inputs()
    checks = {'folds': 0, 'pools': 0, 'classifiers': 0, 'saved_outer_models_replayed': 0,
              'real_evaluation_rows_with_repeats': 0, 'all_evaluation_data_real': True}
    for index, entry in manifest['completed_folds'].items():
        fold = splits['folds'][int(index)]; directory = run / fold['fold_id']
        result = read_json(directory / 'results.json')
        assert sha256(directory / 'results.json') == entry['results_sha256']
        assert result['status'] == 'complete'
        for name, digest in result['artifact_sha256'].items():
            assert sha256(directory / name) == digest, name
        assert result['selection'] == select_ratios(
            [r for r in result['records'] if r['phase'] == 'inner'], classic['models'])
        assert result['selection'] == read_json(directory / 'inner_selection_frozen.json')['selection']
        for phase, train_key, target_key in [('inner', 'inner_train', 'inner_validation'),
                                            ('outer', 'outer_train', 'outer_test')]:
            train = data.loc[fold[train_key]['sample_ids']]
            target = data.loc[fold[target_key]['sample_ids']]
            assert not set(train.participant_id) & set(target.participant_id)
            prep = joblib.load(SOURCE / fold['fold_id'] / f'{phase}_preprocessing.joblib')
            assert prep['fit_ids'] == train.index.tolist()
            x = prep['preprocessor'].transform(train); xt = prep['preprocessor'].transform(target)
            for seed in manifest['frozen']['seeds']:
                anchors = nested_anchors(len(train), seed)
                for arm in ARMS:
                    path = directory / f'{phase}_{arm}_seed{seed}_pool5x.npz'
                    with np.load(path, allow_pickle=False) as pool:
                        np.testing.assert_array_equal(pool['anchor_indices'], anchors)
                        np.testing.assert_array_equal(pool['anchor_ids'], np.asarray(train.index[anchors], str))
                        np.testing.assert_array_equal(pool['real_fit_ids'], np.asarray(train.index, str))
                        np.testing.assert_array_equal(pool['y_generated'], train.class_id.to_numpy(int)[anchors])
                        features = pool['X_generated']
                        assert features.shape == (5 * len(train), 175) and np.isfinite(features).all()
                        assert not set(pool['anchor_ids']) & set(target.index)
                        np.testing.assert_array_equal(features[:, 153:], x[anchors, 153:])
                        for r in range(1, 6):
                            np.testing.assert_array_equal(np.bincount(anchors[:r * len(train)]),
                                                          np.full(len(train), r))
                        if arm == 'transformer':
                            assert prep['codec'].ratio_audit(features)['ratio_max_relative_error'] < 1e-8
                        if arm == 'duplicate':
                            np.testing.assert_array_equal(features, x[anchors])
                    checks['pools'] += 1
            phase_records = [r for r in result['records'] if r['phase'] == phase]
            expected = 2 + 2 * 5 * len(ARMS) * len(manifest['frozen']['seeds'])
            assert len(phase_records) == expected
            seen = set()
            for r in phase_records:
                key = (r['model'], r['arm'], r['ratio'], r['seed'])
                assert key not in seen
                seen.add(key)
                assert r['evaluation_data'] == 'real_only'
                assert r['train_rows'] == (1 + r['ratio']) * len(train)
                assert r['target_ids'] == target.index.tolist()
                assert r['target_subjects'] == target.participant_id.tolist()
                np.testing.assert_array_equal(r['y_true'], target.class_id)
                scores = subject_mean_metrics(target.class_id.to_numpy(), np.asarray(r['y_pred']),
                                              target.participant_id.to_numpy())
                for m in METRICS:
                    assert abs(scores[m] - r[m]) < 1e-12
                if phase == 'outer':
                    estimator = joblib.load(directory / r['model_file'])
                    np.testing.assert_array_equal(estimator.predict(xt), r['y_pred'])
                    checks['saved_outer_models_replayed'] += 1
                checks['classifiers'] += 1
                checks['real_evaluation_rows_with_repeats'] += len(target)
        checks['folds'] += 1
    report = ROOT / 'reports' / run.name
    per_seed = pd.read_csv(report / 'per_seed.tsv', sep='\t')
    per_subject = pd.read_csv(report / 'per_subject.tsv', sep='\t')
    group = ['fold_id', 'model', 'arm', 'ratio']
    recomputed = per_seed.groupby(group)[METRICS].mean().sort_index()
    np.testing.assert_allclose(recomputed, per_subject.set_index(group)[METRICS].sort_index(), atol=1e-12)
    fixed = pd.read_csv(report / 'fixed_ratio_summary.tsv', sep='\t')
    means = per_subject.groupby(['model', 'arm', 'ratio'])[METRICS].mean().sort_index()
    reported = fixed.set_index(['model', 'arm', 'ratio'])[[m + '_mean' for m in METRICS]].sort_index()
    np.testing.assert_allclose(means, reported, atol=1e-12)
    checks['status'] = 'PASS'
    write_json(report / 'independent_validation.json', checks)
    return checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'artifacts/augmentation_sweep_1to5_v1')
    args = parser.parse_args()
    print(audit(args.run.resolve()))
