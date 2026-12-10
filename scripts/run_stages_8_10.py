"""Frozen nested LOSO feature-flow experiment with auditable inner diagnostics."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from feature_flow import train_flow, generate, tensors, fixed_flow_loss, shuffle_within_groups
from flow_diagnostics import diagnostics, training_anchor_memorization
from classic_experiments import classifier, matching_anchors, subject_mean_metrics, metrics
from fold_preprocessing import FoldPreprocessor
from prepare_reference_pipeline import sha256, write_json
from run_stages_6_7 import load_inputs, predict_rows

RUN = ROOT / 'artifacts/stages_8_10_v1'
REPORT = ROOT / 'reports/stages_8_10'
CONFIG = ROOT / 'configs/stages_8_10_v1.json'


def save_model(path, model, mapping, info, fit_ids, preprocessor, config):
    torch.save({'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
                'subject_mapping': mapping, 'training': info, 'fit_ids': list(fit_ids),
                'config': config}, path)
    joblib.dump(preprocessor, path.with_suffix('.preprocessor.joblib'), compress=3)


def process_fold(index):
    torch.set_num_threads(1)
    config = json.loads(CONFIG.read_text())
    classic, schema, splits, data = load_inputs()
    fold = splits['folds'][index]; fid = fold['fold_id']
    directory = RUN / fid; directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'results.json').exists():
        return json.loads((directory / 'results.json').read_text())['summary']
    start = time.perf_counter()
    def progress(status):
        write_json(directory / 'progress.json', {'status': status, 'seconds': time.perf_counter() - start})
    base = ROOT / 'artifacts/stages_6_7_v1' / fid
    params = json.loads((base / 'inner_selection_frozen.json').read_text())['classifier_params']
    preprocessors = joblib.load(base / 'fused_preprocessors.joblib')
    columns = schema['features']['fused']; logs = [c for c in schema['log_before_standardization'] if c in columns]
    inner = data.loc[fold['inner_train']['sample_ids']]
    validation = data.loc[fold['inner_validation']['sample_ids']]
    outer = data.loc[fold['outer_train']['sample_ids']]
    early = data.loc[fold['generator_early_stopping']['train_ids']]
    early_val = data.loc[fold['generator_early_stopping']['validation_ids']]
    early_pre = FoldPreprocessor(columns, logs).fit(early)
    # Verify the inherited transforms before any new fit.
    for phase, frame in [('inner', inner), ('outer', outer)]:
        fresh = FoldPreprocessor(columns, logs).fit(frame)
        np.testing.assert_array_equal(fresh.transform(frame), preprocessors[phase].transform(frame))
    xi = preprocessors['inner'].transform(inner); xv = preprocessors['inner'].transform(validation)
    xe = early_pre.transform(early); xev = early_pre.transform(early_val)
    y = lambda frame: frame.class_id.to_numpy(int)
    subjects = lambda frame: frame.participant_id.to_numpy()
    result = {'fold_id': fid, 'training': [], 'inner_scores': [], 'outer_scores': [], 'diagnostics': [],
              'generation_audit': [], 'tstr': [], 'status': 'running'}
    predictions = []; inner_predictions = []; models = {}; epoch_counts = {}
    (directory / 'generation').mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        for seed in config['seeds']:
            progress(f'epoch_selection_seed_{seed}')
            early_model, mapping, info = train_flow(xe, y(early), subjects(early), config, seed, 'cpu',
                validation=(xev, y(early_val), subjects(early_val)))
            info.update({'phase': 'early', 'seed': seed, 'fit_ids': early.sample_id.tolist(),
                         'validation_ids': early_val.sample_id.tolist()})
            result['training'].append(info); epoch_counts[seed] = info['selected_epochs']
            save_model(directory / f'early_seed{seed}.pt', early_model, mapping, info, early.index, early_pre, config)
            permutation = shuffle_within_groups(subjects(early_val), y(early_val), seed)
            values = tensors(xev, y(early_val), subjects(early_val), mapping, 'cpu')
            seen_loss = fixed_flow_loss(early_model, values, seed + 7000)
            seen_shuffle = fixed_flow_loss(early_model, values, seed + 7000, eye_permutation=permutation)
            progress(f'inner_refit_seed_{seed}_epochs_{epoch_counts[seed]}')
            model, mapping, info = train_flow(xi, y(inner), subjects(inner), config, seed, 'cpu', epochs=epoch_counts[seed])
            info.update({'phase': 'inner', 'seed': seed, 'fit_ids': inner.sample_id.tolist()})
            result['training'].append(info); models[seed] = (model, mapping)
            save_model(directory / f'inner_seed{seed}.pt', model, mapping, info, inner.index, preprocessors['inner'], config)
            bounds = (xi[:, :153].min(0), xi[:, :153].max(0))
            # All identities in these diagnostics are unknown and map to null.
            assert not set(subjects(validation)) & set(mapping)
            all_val = np.arange(len(validation))
            synthetic, val_clip = generate(model, mapping, xv, y(validation), subjects(validation), all_val,
                seed + 200000, bounds, config['sampling']['steps'])
            permutation = shuffle_within_groups(subjects(validation), y(validation), seed)
            shuffled = xv.copy(); shuffled[:, 153:] = xv[permutation, 153:]
            shuffled_syn, _ = generate(model, mapping, shuffled, y(validation), subjects(validation), all_val,
                seed + 200000, bounds, config['sampling']['steps'])
            # Evaluate EEG consistency with the original eye targets, not shuffled targets.
            shuffled_syn[:, 153:] = xv[:, 153:]
            diag = diagnostics(xi, xv, synthetic, shuffled_syn, subjects(validation))
            values = tensors(xv, y(validation), subjects(validation), mapping, 'cpu')
            diag.update({'seed': seed, 'seen_subject_flow_loss': seen_loss, 'seen_subject_shuffled_flow_loss': seen_shuffle,
                         'unseen_subject_flow_loss': fixed_flow_loss(model, values, seed + 7000),
                         'unseen_subject_shuffled_flow_loss': fixed_flow_loss(model, values, seed + 7000, eye_permutation=permutation),
                         'validation_clipped_fraction': val_clip['clipped_fraction']})
            np.savez_compressed(directory / 'generation' / f'validation_diagnostic_seed{seed}.npz',
                X_generated=synthetic, X_shuffled_eye_generated=shuffled_syn,
                condition_ids=np.asarray(validation.index, str), role=np.array('diagnostic_only_not_augmentation'))
            # 100% synthetic training for TSTR, conditioned only on inner-training rows.
            full_synthetic, _ = generate(model, mapping, xi, y(inner), subjects(inner), np.arange(len(inner)),
                seed + 300000, bounds, config['sampling']['steps'])
            diag.update(training_anchor_memorization(xi, full_synthetic)); result['diagnostics'].append(diag)
            np.savez_compressed(directory / 'generation' / f'tstr_seed{seed}.npz', X_generated=full_synthetic,
                anchor_ids=np.asarray(inner.index, str), y_generated=y(inner))
            for name in classic['models']:
                estimator = classifier(name, params[f'fused/{name}'], classic).fit(full_synthetic, y(inner))
                pred = estimator.predict(xv)
                result['tstr'].append({'model': name, 'seed': seed,
                    **subject_mean_metrics(y(validation), pred, subjects(validation))})
            for ratio in config['ratios']:
                anchors = matching_anchors(subjects(inner), y(inner), ratio, seed)
                for arm in ['fm', 'fm_no_eye', 'fm_no_subject']:
                    generated, audit = generate(model, mapping, xi, y(inner), subjects(inner), anchors, seed + 100000,
                        bounds, config['sampling']['steps'], null_eye=arm == 'fm_no_eye', null_subject=arm == 'fm_no_subject')
                    result['generation_audit'].append({'phase': 'inner', 'arm': arm, 'ratio': ratio, 'seed': seed, **audit})
                    np.savez_compressed(directory / 'generation' / f'inner_{arm}_ratio{int(ratio*100)}_seed{seed}.npz',
                        X_generated=generated, y_generated=y(inner)[anchors], anchor_ids=np.asarray(inner.index[anchors], str))
                    for name in classic['models']:
                        estimator = classifier(name, params[f'fused/{name}'], classic).fit(np.r_[xi, generated], np.r_[y(inner), y(inner)[anchors]])
                        pred = estimator.predict(xv)
                        result['inner_scores'].append({'model': name, 'arm': arm, 'ratio': ratio, 'seed': seed,
                            **subject_mean_metrics(y(validation), pred, subjects(validation))})
                        inner_predictions.extend(predict_rows(validation, pred, fid, name, 'fused', arm, ratio, seed))
        # Choices depend only on inner folds. Outer features/test labels are accessed below.
        selection = []
        scores = pd.DataFrame(result['inner_scores'])
        for name in classic['models']:
            subset = scores[(scores.model == name) & (scores.arm == 'fm')]
            ranked = subset.groupby('ratio')[['balanced_accuracy', 'macro_f1']].mean().reset_index().sort_values(
                ['balanced_accuracy', 'macro_f1', 'ratio'], ascending=[False, False, True])
            selection.append({'model': name, 'selected_ratio': float(ranked.iloc[0].ratio), 'candidates': ranked.to_dict('records')})
        result['ratio_selection'] = selection
        write_json(directory / 'inner_selection_frozen.json', {'ratios': selection, 'epochs': epoch_counts,
            'classifier_params': params, 'frozen_utc': datetime.now(timezone.utc).isoformat()})
        pd.DataFrame(inner_predictions).to_csv(directory / 'inner_predictions.tsv', sep='\t', index=False)
        test = data.loc[fold['outer_test']['sample_ids']]
        xo = preprocessors['outer'].transform(outer); xt = preprocessors['outer'].transform(test)
        bounds = (xo[:, :153].min(0), xo[:, :153].max(0))
        for seed in config['seeds']:
            progress(f'outer_refit_seed_{seed}')
            model, mapping, info = train_flow(xo, y(outer), subjects(outer), config, seed, 'cpu', epochs=epoch_counts[seed])
            info.update({'phase': 'outer', 'seed': seed, 'fit_ids': outer.sample_id.tolist()}); result['training'].append(info)
            save_model(directory / f'outer_seed{seed}.pt', model, mapping, info, outer.index, preprocessors['outer'], config)
            for ratio in config['ratios']:
                anchors = matching_anchors(subjects(outer), y(outer), ratio, seed)
                generated, audit = generate(model, mapping, xo, y(outer), subjects(outer), anchors, seed + 100000, bounds, config['sampling']['steps'])
                result['generation_audit'].append({'phase': 'outer', 'arm': 'fm', 'ratio': ratio, 'seed': seed, **audit})
                np.savez_compressed(directory / 'generation' / f'outer_fm_ratio{int(ratio*100)}_seed{seed}.npz',
                    X_generated=generated, y_generated=y(outer)[anchors], anchor_ids=np.asarray(outer.index[anchors], str))
                # Verify identical anchors and real eye vectors against the saved duplication controls.
                control = np.load(base / 'augmentation' / f'duplicate_ratio{int(ratio*100)}_seed{seed}.npz')
                np.testing.assert_array_equal(control['anchor_ids'], np.asarray(outer.index[anchors], str))
                np.testing.assert_array_equal(control['X_generated'][:, 153:], generated[:, 153:])
                for name in classic['models']:
                    estimator = classifier(name, params[f'fused/{name}'], classic).fit(np.r_[xo, generated], np.r_[y(outer), y(outer)[anchors]])
                    pred = estimator.predict(xt)
                    result['outer_scores'].append({'model': name, 'arm': 'fm', 'ratio': ratio, 'seed': seed, **metrics(y(test), pred)})
                    predictions.extend(predict_rows(test, pred, fid, name, 'fused', 'fm', ratio, seed))
                    joblib.dump(estimator, directory / f'classifier_{name}_ratio{int(ratio*100)}_seed{seed}.joblib', compress=3)
    pd.DataFrame(predictions).to_csv(directory / 'outer_predictions.tsv', sep='\t', index=False)
    result['status'] = 'complete'
    result['summary'] = {'fold_id': fid, 'seconds': time.perf_counter() - start, 'selected_epochs': epoch_counts}
    result['artifact_sha256'] = {p.relative_to(directory).as_posix(): sha256(p) for p in directory.rglob('*')
                                if p.is_file() and p.name not in ['results.json', 'progress.json']}
    write_json(directory / 'results.json', result); progress('complete')
    return result['summary']


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--workers', type=int, default=3); parser.add_argument('--fold', type=int)
    args = parser.parse_args(); RUN.mkdir(parents=True, exist_ok=True); REPORT.mkdir(parents=True, exist_ok=True)
    paths = [CONFIG, Path(__file__), ROOT / 'src/feature_flow.py', ROOT / 'src/flow_diagnostics.py',
        ROOT / 'src/classic_experiments.py', ROOT / 'src/fold_preprocessing.py',
        ROOT / 'data/processed/workload_3class_eeg_eye_v1.tsv', ROOT / 'data/processed/feature_schema_v1.json',
        ROOT / 'data/splits/nested_loso_v1.json', ROOT / 'configs/stages_6_7_v1.json',
        ROOT / 'artifacts/stages_6_7_v1/run_manifest.json']
    for p in (ROOT / 'artifacts/stages_6_7_v1').glob('loso_sub-*'):
        paths += [p / 'inner_selection_frozen.json', p / 'fused_preprocessors.joblib', p / 'results.json']
    signature = {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}
    manifest_path = RUN / 'run_manifest.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text()); assert old['signature'] == signature, 'Frozen input changed'
    manifest = {'signature': signature, 'status': 'running', 'torch': torch.__version__, 'device': 'cpu',
                'workers': args.workers, 'started_utc': datetime.now(timezone.utc).isoformat(), 'completed_folds': [], 'failed_folds': []}
    write_json(manifest_path, manifest); start = time.perf_counter()
    indices = [args.fold] if args.fold is not None else list(range(12))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(process_fold, i): i for i in indices}
        for future in as_completed(tasks):
            try:
                result = future.result(); manifest['completed_folds'].append(result); print(json.dumps(result), flush=True)
            except Exception as exc:
                import traceback
                manifest['failed_folds'].append({'index': tasks[future], 'error': repr(exc)}); traceback.print_exc()
            write_json(manifest_path, manifest)
    manifest['seconds'] = time.perf_counter() - start
    manifest['status'] = 'failed' if manifest['failed_folds'] else ('complete' if len(indices) == 12 else 'pilot_complete')
    write_json(manifest_path, manifest)
    if manifest['failed_folds']: raise SystemExit(1)


if __name__ == '__main__':
    main()
