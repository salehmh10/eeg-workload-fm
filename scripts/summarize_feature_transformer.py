"""Independently audit saved predictions, identities, splits and checkpoints."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import joblib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import torch
from classic_experiments import matching_anchors, metrics, subject_mean_metrics
from conditional_transformer_flow import build_model, generate_features
from prepare_reference_pipeline import sha256
from run_stages_6_7 import load_inputs


def interval(values, seed=42):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (10000, len(values)), replace=True).mean(1)
    return [float(v) for v in np.quantile(means, [.025, .975])]


def summarize_run(run):
    run = Path(run).resolve(); manifest = json.loads((run / 'run_manifest.json').read_text(encoding='utf-8'))
    for path, digest in manifest['signature'].items():
        if sha256(Path(path)) != digest: raise ValueError(f'Changed input: {path}')
    _, schema, splits, data = load_inputs(); config = manifest['config']; kind = manifest['kind']
    report = ROOT / 'reports' / run.name; report.mkdir(parents=True, exist_ok=True)
    selected = []; diagnostics = []; inner_scores = []; tstr = []; training = []
    checks = {'folds': 0, 'checkpoints': 0, 'augmentation_files': 0, 'classifier_replays': 0, 'generation_replays': 0}
    for index in sorted(map(int, manifest['completed_folds'])):
        fold = splits['folds'][index]; fid = fold['fold_id']; directory = run / fid
        result = json.loads((directory / 'results.json').read_text(encoding='utf-8'))
        assert result['status'] == 'complete' and result['kind'] == kind
        for path, digest in result['artifact_sha256'].items():
            assert sha256(directory / path) == digest, path
        phases = {'early': fold['generator_early_stopping']['train_ids'],
                  'inner': fold['inner_train']['sample_ids'], 'outer': fold['outer_train']['sample_ids']}
        prep = {p: joblib.load(directory / f'{p}_preprocessing.joblib') for p in phases}
        for record in result['training']:
            phase = record['phase']; seed = record['seed']
            assert record['fit_ids'] == phases[phase] == prep[phase]['fit_ids']
            assert not set(phases[phase]) & set(fold['outer_test']['sample_ids'])
            checkpoint = torch.load(directory / f'{phase}_seed{seed}.pt', map_location='cpu', weights_only=False)
            assert checkpoint['status'] == 'complete'
            assert set(checkpoint['subject_mapping']) == set(data.loc[phases[phase]].participant_id)
            assert all(torch.isfinite(value).all() for value in checkpoint['state_dict'].values())
            if phase == 'early':
                assert record['validation_ids'] == fold['generator_early_stopping']['validation_ids']
                assert not set(record['fit_ids']) & set(record['validation_ids'])
                losses = [v for v in record['history'] if 'validation_loss' in v]
                assert record['selected_epochs'] == min(losses, key=lambda v: v['validation_loss'])['epoch']
            else:
                early = next(r for r in result['training'] if r['phase'] == 'early' and r['seed'] == seed)
                assert record['selected_epochs'] == early['selected_epochs'] == len(record['history'])
            checks['checkpoints'] += 1
            training.append({'fold_id': fid, **{k: v for k, v in record.items() if k not in ['history', 'fit_ids', 'validation_ids']}})
        table = pd.read_csv(directory / 'outer_predictions.tsv', sep='\t')
        inner_table = pd.read_csv(directory / 'inner_predictions.tsv', sep='\t')
        for phase, rows, records, target_key in [('outer', table, result['outer_scores'], 'outer_test'),
                                                ('inner', inner_table, result['inner_scores'], 'inner_validation')]:
            target = data.loc[fold[target_key]['sample_ids']]
            for record in records:
                part = rows[(rows.model == record['model']) & (rows.arm == record['arm']) &
                            (rows.ratio == record['ratio']) & (rows.seed == record['seed'])]
                assert len(part) == len(target) and set(part.sample_id) == set(target.index)
                np.testing.assert_array_equal(part.y_true, data.loc[part.sample_id].class_id)
                score = (metrics(part.y_true, part.y_pred) if phase == 'outer' else
                    subject_mean_metrics(part.y_true.to_numpy(), part.y_pred.to_numpy(), part.participant_id.to_numpy()))
                for key in score: assert abs(score[key] - record[key]) < 1e-10
                if phase == 'outer':
                    suffix = 'real' if record['arm'] == 'real' else f'{record["arm"]}_ratio{int(record["ratio"]*100)}_seed{record["seed"]}'
                    clf = joblib.load(directory / f'classifier_{record["model"]}_{suffix}.joblib')
                    np.testing.assert_array_equal(clf.predict(prep['outer']['preprocessor'].transform(target)),
                                                  part.set_index('sample_id').loc[target.index].y_pred)
                    checks['classifier_replays'] += 1
        for phase in ['inner', 'outer']:
            frame = data.loc[phases[phase]]; x = prep[phase]['preprocessor'].transform(frame)
            for seed in config['seeds']:
                for ratio in config['ratios']:
                    anchors = matching_anchors(frame.participant_id.to_numpy(), frame.class_id.to_numpy(int), ratio, seed)
                    arms = [kind, kind + '_no_eye', kind + '_no_subject'] if phase == 'inner' else [kind, 'duplicate', 'gaussian_class_subject', 'gaussian_class_subject_eye']
                    for arm in arms:
                        saved = np.load(directory / 'generation' / f'{phase}_{arm}_ratio{int(ratio*100)}_seed{seed}.npz')
                        np.testing.assert_array_equal(saved['anchor_ids'], np.asarray(frame.index[anchors], str))
                        np.testing.assert_array_equal(saved['y_generated'], frame.class_id.to_numpy()[anchors])
                        np.testing.assert_array_equal(saved['X_generated'][:, 153:], x[anchors, 153:])
                        assert np.isfinite(saved['X_generated']).all()
                        if arm.startswith(kind):
                            audit = prep[phase]['codec'].ratio_audit(saved['X_generated'])
                            assert audit['ratio_max_relative_error'] < 1e-8
                        checks['augmentation_files'] += 1
                # Replay one small generated subset per completed fold/phase.
                if seed == config['seeds'][0]:
                    checkpoint = torch.load(directory / f'{phase}_seed{seed}.pt', map_location='cpu', weights_only=False)
                    replay_device = manifest['runtime']['device']
                    if replay_device == 'cuda' and not torch.cuda.is_available():
                        checks['generation_replays_skipped_cuda_unavailable'] = checks.get('generation_replays_skipped_cuda_unavailable', 0) + 1
                        continue
                    model = build_model(kind, len(checkpoint['subject_mapping']), config).to(replay_device)
                    model.load_state_dict(checkpoint['state_dict']); model.eval()
                    ratio = config['ratios'][0]
                    anchors = matching_anchors(frame.participant_id.to_numpy(), frame.class_id.to_numpy(int), ratio, seed)
                    saved = np.load(directory / 'generation' / f'{phase}_{kind}_ratio{int(ratio*100)}_seed{seed}.npz')
                    # Replay on the original device: CPU and CUDA have
                    # different pseudorandom streams for the same seed.
                    replay, _ = generate_features(model, checkpoint['subject_mapping'], x,
                        frame.class_id.to_numpy(int), frame.participant_id.to_numpy(), anchors, prep[phase]['codec'],
                        seed + 100000, config['sampling']['steps'], config['sampling']['batch_size'])
                    np.testing.assert_allclose(replay, saved['X_generated'], rtol=1e-4, atol=1e-4)
                    checks['generation_replays'] += 1
                    del model
        inner = pd.DataFrame(result['inner_scores'])
        for choice in result['ratio_selection']:
            candidates = inner[(inner.model == choice['model']) & (inner.arm == kind)].groupby('ratio')[
                ['balanced_accuracy', 'macro_f1']].mean().reset_index().sort_values(
                    ['balanced_accuracy', 'macro_f1', 'ratio'], ascending=[False, False, True])
            assert float(candidates.iloc[0].ratio) == choice['selected_ratio']
            for row in result['outer_scores']:
                if row['model'] == choice['model'] and (row['arm'] == 'real' or row['ratio'] == choice['selected_ratio']):
                    selected.append({'fold_id': fid, **row})
        diagnostics.extend({'fold_id': fid, **r} for r in result['diagnostics'])
        inner_scores.extend({'fold_id': fid, **r} for r in result['inner_scores'])
        tstr.extend({'fold_id': fid, **r} for r in result['tstr']); checks['folds'] += 1
    if not selected:
        raise ValueError('No completed folds to summarize')
    def save(rows, name):
        pd.DataFrame(rows).to_csv(report / name, sep='\t', index=False, float_format='%.12g')
    save(selected, 'selected_per_seed.tsv'); save(diagnostics, 'diagnostics.tsv')
    save(inner_scores, 'inner_condition_ablations.tsv'); save(tstr, 'tstr.tsv'); save(training, 'training.tsv')
    keys = ['accuracy', 'balanced_accuracy', 'macro_f1']
    per_subject = pd.DataFrame(selected).groupby(['fold_id', 'model', 'arm'])[keys].mean().reset_index()
    save(per_subject, 'selected_per_subject.tsv')
    summary = []
    for (model, arm), group in per_subject.groupby(['model', 'arm']):
        row = {'model': model, 'arm': arm, 'subjects': len(group)}
        for key in keys:
            row[key] = float(group[key].mean())
            lo, hi = interval(group[key]); row[key + '_ci_low'] = lo; row[key + '_ci_high'] = hi
        summary.append(row)
    save(summary, 'summary.tsv')
    comparisons = []
    if checks['folds'] == 12 and not manifest['smoke']:
        for model, group in per_subject.groupby('model'):
            wide = group.pivot(index='fold_id', columns='arm', values='balanced_accuracy')
            for arm in ['real', 'duplicate', 'gaussian_class_subject', 'gaussian_class_subject_eye']:
                delta = wide[kind] - wide[arm]; lo, hi = interval(delta)
                p = float(wilcoxon(delta).pvalue) if np.any(delta) else 1.0
                comparisons.append({'model': model, 'control': arm, 'delta_ba': float(delta.mean()),
                                    'ci_low': lo, 'ci_high': hi, 'p': p})
        order = np.argsort([r['p'] for r in comparisons]); running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1., comparisons[i]['p'] * (len(order) - rank)))
            comparisons[i]['p_holm'] = running
        save(comparisons, 'exploratory_paired_comparisons.tsv')
    checks['status'] = 'SMOKE_PASS' if manifest['smoke'] else ('PASS' if checks['folds'] == 12 else 'PARTIAL_PASS')
    (report / 'validation.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
    text = [f"Run: {run.name}", f"Validation: {checks['status']}",
        'Means weight each test subject equally after averaging generator seeds.',
        'Controls are evaluated at the ratio selected by the neural arm, in the same runtime.',
        'Gaussian controls do not reconstruct derived ratios. Neural arms do.',
        'Ablations drop conditions at inference; they are not separately retrained models.',
        'C2ST AUC must be read with per-person direction and absolute distance from 0.5.',
        'This cohort was examined previously: further model comparisons are exploratory.',
        'Existing per-person unlabeled calibration and offline preprocessing remain in use.', '']
    if manifest['smoke']: text += ['SMOKE ONLY: these scores are not research results.', '']
    text += [f"{r['model']} | {r['arm']} | BA={r['balanced_accuracy']:.4%} | Accuracy={r['accuracy']:.4%}" for r in summary]
    (report / 'report.txt').write_text('\n'.join(text) + '\n', encoding='utf-8')
    print(json.dumps({'report': str(report), **checks}), flush=True)
    return checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args(); torch.set_num_threads(2)
    summarize_run(args.run)
