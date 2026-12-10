"""Train/evaluate feature FM on frozen LOSO splits; defaults to the Transformer.

Run --smoke for a separate 2-epoch integration check, or --benchmark for timing.
No historical outputs are overwritten. One GPU process only; epoch checkpoints
allow the same command to resume. Controls are refitted in the current runtime.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from conditional_transformer_flow import (FeatureCodec, build_model, train_model,
    generate_features, validation_loss, values)
from feature_flow import shuffle_within_groups
from fold_preprocessing import FoldPreprocessor
from classic_experiments import (classifier, matching_anchors, subject_mean_metrics,
                                 metrics, ConditionalGaussian)
from flow_diagnostics import diagnostics, training_anchor_memorization
from prepare_reference_pipeline import sha256
from run_stages_6_7 import load_inputs, predict_rows


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def get_preprocessor(schema, frame):
    columns = schema['features']['fused']
    return FoldPreprocessor(columns, [c for c in schema['log_before_standardization'] if c in columns]).fit(frame)


def process_fold(index, run, config, kind, device):
    classic, schema, splits, data = load_inputs()
    fold = splits['folds'][index]; fid = fold['fold_id']
    directory = run / fid; directory.mkdir(parents=True, exist_ok=True)
    completed = directory / 'results.json'
    if completed.exists():
        old = json.loads(completed.read_text(encoding='utf-8'))
        for name, digest in old['artifact_sha256'].items():
            if sha256(directory / name) != digest:
                raise ValueError(f'Completed artifact changed: {name}')
        return old['summary']
    started = time.perf_counter()
    def progress(phase, seed, detail=None):
        value = {'fold': fid, 'phase': phase, 'seed': seed, 'utc': utc(), **(detail or {})}
        write_json(directory / 'progress.json', value)
        print(json.dumps(value), flush=True)
    params = json.loads((ROOT / 'artifacts/stages_6_7_v1' / fid / 'inner_selection_frozen.json').read_text())['classifier_params']
    frames = {phase: data.loc[fold[key]['sample_ids']] for phase, key in
              [('inner', 'inner_train'), ('validation', 'inner_validation'), ('outer', 'outer_train')]}
    frames['early'] = data.loc[fold['generator_early_stopping']['train_ids']]
    frames['early_validation'] = data.loc[fold['generator_early_stopping']['validation_ids']]
    pre = {p: get_preprocessor(schema, frames[p]) for p in ['early', 'inner', 'outer']}
    x = {p: pre[p].transform(frames[p]) for p in pre}
    x['validation'] = pre['inner'].transform(frames['validation'])
    x['early_validation'] = pre['early'].transform(frames['early_validation'])
    codecs = {p: FeatureCodec(schema, pre[p], x[p]) for p in pre}
    for p in pre:
        joblib.dump({'codec': codecs[p], 'preprocessor': pre[p], 'fit_ids': frames[p].sample_id.tolist()},
                    directory / f'{p}_preprocessing.joblib', compress=3)
    y = lambda frame: frame.class_id.to_numpy(int)
    subjects = lambda frame: frame.participant_id.to_numpy()
    result = {'fold_id': fid, 'kind': kind, 'training': [], 'inner_scores': [], 'outer_scores': [],
              'diagnostics': [], 'tstr': [], 'generation_audit': [], 'status': 'running'}
    predictions = []; inner_predictions = []; selected_epochs = {}
    (directory / 'generation').mkdir(exist_ok=True)
    sampling = config['sampling']
    def generate(model, mapping, phase, condition_frame, condition_x, anchors, seed, **kwargs):
        return generate_features(model, mapping, condition_x, y(condition_frame), subjects(condition_frame),
            anchors, codecs[phase], seed, sampling['steps'], sampling['batch_size'], **kwargs)
    def fit(phase, seed, validation=None, epochs=None):
        progress(phase, seed)
        frame = frames[phase]
        model, mapping, info = train_model(kind, x[phase], y(frame), subjects(frame), codecs[phase], config,
            seed, device, checkpoint=directory / f'{phase}_seed{seed}.pt', validation=validation, epochs=epochs,
            progress=lambda detail: progress(phase, seed, detail))
        result['training'].append({**info, 'phase': phase, 'seed': seed, 'fit_ids': frame.sample_id.tolist(),
            'validation_ids': frames['early_validation'].sample_id.tolist() if phase == 'early' else []})
        return model, mapping, info
    inner = frames['inner']; validation = frames['validation']
    for seed in config['seeds']:
        early_model, early_map, info = fit('early', seed,
            validation=(x['early_validation'], y(frames['early_validation']), subjects(frames['early_validation'])))
        selected_epochs[seed] = info['selected_epochs']
        ev = values(x['early_validation'], y(frames['early_validation']), subjects(frames['early_validation']),
                    early_map, codecs['early'], device)
        permutation = shuffle_within_groups(subjects(frames['early_validation']), y(frames['early_validation']), seed)
        seen = validation_loss(early_model, ev, seed + 7000, batch_size=sampling['batch_size'])
        seen_shuffled = validation_loss(early_model, ev, seed + 7000, batch_size=sampling['batch_size'], eye_permutation=permutation)
        del early_model, ev
        model, mapping, _ = fit('inner', seed, epochs=selected_epochs[seed])
        assert not set(mapping) & set(subjects(validation))
        progress('inner_diagnostics', seed)
        anchors = np.arange(len(validation))
        syn, audit = generate(model, mapping, 'inner', validation, x['validation'], anchors, seed + 200000)
        permutation = shuffle_within_groups(subjects(validation), y(validation), seed)
        shuffled = x['validation'].copy(); shuffled[:, 153:] = x['validation'][permutation, 153:]
        shuffled_syn, _ = generate(model, mapping, 'inner', validation, shuffled, anchors, seed + 200000)
        shuffled_syn[:, 153:] = x['validation'][:, 153:]
        diag = diagnostics(x['inner'], x['validation'], syn, shuffled_syn, subjects(validation))
        diag.update({'seed': seed, 'seen_flow_loss': seen, 'seen_shuffled_flow_loss': seen_shuffled,
                     'c2st_mean_abs_distance_from_half': float(np.mean(np.abs(np.asarray(diag['c2st_auc_folds']) - .5))),
                     **audit})
        np.savez_compressed(directory / 'generation' / f'validation_diagnostic_seed{seed}.npz',
            X_generated=syn, X_shuffled_eye_generated=shuffled_syn, condition_ids=np.asarray(validation.index, str),
            role=np.array('diagnostic_only_not_augmentation'))
        full, audit = generate(model, mapping, 'inner', inner, x['inner'], np.arange(len(inner)), seed + 300000)
        diag.update(training_anchor_memorization(x['inner'], full)); result['diagnostics'].append(diag)
        np.savez_compressed(directory / 'generation' / f'tstr_seed{seed}.npz', X_generated=full,
                            anchor_ids=np.asarray(inner.index, str), y_generated=y(inner))
        for name in classic['models']:
            estimator = classifier(name, params[f'fused/{name}'], classic).fit(full, y(inner))
            result['tstr'].append({'model': name, 'seed': seed,
                **subject_mean_metrics(y(validation), estimator.predict(x['validation']), subjects(validation))})
        for ratio in config['ratios']:
            anchors = matching_anchors(subjects(inner), y(inner), ratio, seed)
            for arm in [kind, kind + '_no_eye', kind + '_no_subject']:
                generated, audit = generate(model, mapping, 'inner', inner, x['inner'], anchors, seed + 100000,
                    null_eye=arm.endswith('_no_eye'), null_subject=arm.endswith('_no_subject'))
                np.testing.assert_array_equal(generated[:, 153:], x['inner'][anchors, 153:])
                result['generation_audit'].append({'phase': 'inner', 'arm': arm, 'ratio': ratio, 'seed': seed, **audit})
                np.savez_compressed(directory / 'generation' / f'inner_{arm}_ratio{int(ratio*100)}_seed{seed}.npz',
                    X_generated=generated, y_generated=y(inner)[anchors], anchor_ids=np.asarray(inner.index[anchors], str))
                for name in classic['models']:
                    estimator = classifier(name, params[f'fused/{name}'], classic).fit(
                        np.r_[x['inner'], generated], np.r_[y(inner), y(inner)[anchors]])
                    pred = estimator.predict(x['validation'])
                    result['inner_scores'].append({'model': name, 'arm': arm, 'ratio': ratio, 'seed': seed,
                        **subject_mean_metrics(y(validation), pred, subjects(validation))})
                    inner_predictions.extend(predict_rows(validation, pred, fid, name, 'fused', arm, ratio, seed))
        del model
    scores = pd.DataFrame(result['inner_scores']); selection = []
    for name in classic['models']:
        candidates = scores[(scores.model == name) & (scores.arm == kind)].groupby('ratio')[
            ['balanced_accuracy', 'macro_f1']].mean().reset_index().sort_values(
                ['balanced_accuracy', 'macro_f1', 'ratio'], ascending=[False, False, True])
        selection.append({'model': name, 'selected_ratio': float(candidates.iloc[0].ratio),
                          'candidates': candidates.to_dict('records')})
    result['ratio_selection'] = selection
    write_json(directory / 'inner_selection_frozen.json', {'ratios': selection, 'epochs': selected_epochs,
        'classifier_params': params, 'frozen_utc': utc(), 'kind': kind})
    pd.DataFrame(inner_predictions).to_csv(directory / 'inner_predictions.tsv', sep='\t', index=False)
    # Access test features only after the selection file has been written.
    test = data.loc[fold['outer_test']['sample_ids']]; outer = frames['outer']
    xt = pre['outer'].transform(test); xo = x['outer']
    for name in classic['models']:
        fitted = classifier(name, params[f'fused/{name}'], classic).fit(xo, y(outer))
        pred = fitted.predict(xt)
        result['outer_scores'].append({'model': name, 'arm': 'real', 'ratio': 0., 'seed': 0, **metrics(y(test), pred)})
        predictions.extend(predict_rows(test, pred, fid, name, 'fused', 'real', 0., 0))
        joblib.dump(fitted, directory / f'classifier_{name}_real.joblib', compress=3)
    gaussians = {arm: ConditionalGaussian(153, arm.endswith('_eye')).fit(xo, subjects(outer), y(outer))
                 for arm in ['gaussian_class_subject', 'gaussian_class_subject_eye']}
    for seed in config['seeds']:
        model, mapping, _ = fit('outer', seed, epochs=selected_epochs[seed])
        progress('outer_generation_and_classifiers', seed)
        for ratio in config['ratios']:
            anchors = matching_anchors(subjects(outer), y(outer), ratio, seed)
            generated, audit = generate(model, mapping, 'outer', outer, xo, anchors, seed + 100000)
            result['generation_audit'].append({'phase': 'outer', 'arm': kind, 'ratio': ratio, 'seed': seed, **audit})
            arms = {kind: generated, 'duplicate': xo[anchors].copy()}
            for arm, sampler in gaussians.items():
                # Gaussian is left as the historical statistical control; it
                # does not enforce the 15 identities. Record this explicitly.
                arms[arm], _ = sampler.generate(xo, subjects(outer), y(outer), anchors, seed + 100000)
            for arm, features in arms.items():
                np.testing.assert_array_equal(features[:, 153:], xo[anchors, 153:])
                np.savez_compressed(directory / 'generation' / f'outer_{arm}_ratio{int(ratio*100)}_seed{seed}.npz',
                    X_generated=features, y_generated=y(outer)[anchors], anchor_ids=np.asarray(outer.index[anchors], str))
                for name in classic['models']:
                    fitted = classifier(name, params[f'fused/{name}'], classic).fit(
                        np.r_[xo, features], np.r_[y(outer), y(outer)[anchors]])
                    pred = fitted.predict(xt)
                    result['outer_scores'].append({'model': name, 'arm': arm, 'ratio': ratio, 'seed': seed, **metrics(y(test), pred)})
                    predictions.extend(predict_rows(test, pred, fid, name, 'fused', arm, ratio, seed))
                    joblib.dump(fitted, directory / f'classifier_{name}_{arm}_ratio{int(ratio*100)}_seed{seed}.joblib', compress=3)
        del model
    pd.DataFrame(predictions).to_csv(directory / 'outer_predictions.tsv', sep='\t', index=False)
    result['status'] = 'complete'
    result['summary'] = {'fold_id': fid, 'kind': kind, 'seconds': time.perf_counter() - started,
                         'selected_epochs': selected_epochs}
    result['artifact_sha256'] = {p.relative_to(directory).as_posix(): sha256(p) for p in directory.rglob('*')
        if p.is_file() and p.name not in ['results.json', 'progress.json'] and p.suffix != '.tmp'}
    write_json(completed, result); progress('complete', None)
    return result['summary']


def runtime(device):
    return {'python': sys.version, 'executable': sys.executable, 'device': device,
            'cpu_threads': torch.get_num_threads(),
            'gpu': torch.cuda.get_device_name() if device.startswith('cuda') else None,
            'packages': {p: importlib.metadata.version(p) for p in ['torch', 'numpy', 'pandas', 'scikit-learn', 'scipy', 'joblib']}}


def benchmark(config, kind, device, epochs):
    """Real first-fold training and sampler timing; no outer-test evaluation."""
    _, schema, splits, data = load_inputs(); fold = splits['folds'][0]
    frame = data.loc[fold['generator_early_stopping']['train_ids']]
    val = data.loc[fold['generator_early_stopping']['validation_ids']]
    pre = get_preprocessor(schema, frame); x = pre.transform(frame); xv = pre.transform(val)
    codec = FeatureCodec(schema, pre, x)
    y = frame.class_id.to_numpy(int); subjects = frame.participant_id.to_numpy()
    cfg = copy.deepcopy(config)
    start = time.perf_counter()
    model, mapping, info = train_model(kind, x, y, subjects, codec, cfg, 11, device, epochs=epochs)
    training_seconds = time.perf_counter() - start
    # First epoch includes warmup; per-step extrapolation is intentionally conservative.
    start = time.perf_counter()
    loss = validation_loss(model, values(xv, val.class_id.to_numpy(int), val.participant_id.to_numpy(), mapping, codec, device),
                           7011, cfg['training']['validation_noise_repeats'], cfg['training']['batch_size'])
    validation_seconds = time.perf_counter() - start
    n = min(128, len(x)); start = time.perf_counter()
    generated, audit = generate_features(model, mapping, x, y, subjects, np.arange(n), codec, 100011,
                                          cfg['sampling']['steps'], cfg['sampling']['batch_size'])
    generation_seconds = time.perf_counter() - start
    steps_per_epoch = sum(math_ceil(len(f[p]['sample_ids']) / cfg['training']['batch_size'])
        for f in splits['folds'] for p in ['inner_train', 'outer_train'])
    steps_per_epoch += sum(math_ceil(len(f['generator_early_stopping']['train_ids']) / cfg['training']['batch_size'])
                           for f in splits['folds'])
    seconds_per_step = training_seconds / info['optimizer_steps']
    # Per-seed inner: 2*val + full synthetic + 3 arms*(25%+50%). Outer: 25%+50%.
    generation_rows = sum(2 * len(f['inner_validation']['sample_ids']) +
        3.25 * len(f['inner_train']['sample_ids']) + .75 * len(f['outer_train']['sample_ids']) for f in splits['folds'])
    expected_generation = generation_rows * len(cfg['seeds']) * generation_seconds / n
    overhead = 12 * len(cfg['seeds']) * (cfg['training']['max_epochs'] / cfg['training']['validation_every']) * validation_seconds
    full_training = seconds_per_step * steps_per_epoch * len(cfg['seeds']) * cfg['training']['max_epochs']
    result = {'runtime': runtime(device), 'kind': kind, 'epochs_measured': epochs,
        'parameter_count': info['parameter_count'], 'training_seconds': training_seconds,
        'optimizer_steps': info['optimizer_steps'], 'seconds_per_optimizer_step': seconds_per_step,
        'validation_seconds_four_repeats': validation_seconds, 'validation_loss_not_a_quality_result': loss,
        'generation_rows_measured': n, 'generation_seconds': generation_seconds,
        'cuda_peak_memory_mib': torch.cuda.max_memory_allocated() / 2**20 if device.startswith('cuda') else None,
        'generation_audit': audit, 'full_12fold_3seed_max_epoch_neural_hours': (full_training + overhead + expected_generation) / 3600,
        'estimate_excludes': 'RF/SVM fits, diagnostics, disk IO, thermal throttling; early stopping can shorten training.',
        'config': config, 'utc': utc()}
    path = ROOT / 'reports/feature_transformer_setup' / f'benchmark_{kind}_{device.replace(":", "_")}.json'
    write_json(path, result); print(json.dumps(result, indent=2), flush=True)
    return result


def math_ceil(x):
    import math
    return math.ceil(x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/feature_transformer_v1.json')
    parser.add_argument('--model', choices=['transformer', 'resmlp', 'transformer_memory'], default='transformer')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--fold', type=int, nargs='+', help='Zero-based fold indices; omitted means all 12')
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--max-epochs', type=int)
    parser.add_argument('--run-name', help='New run name required for non-smoke overrides')
    parser.add_argument('--smoke', action='store_true', help='Separate output; 1 fold, 1 seed, 2 epochs, 4 sampler steps')
    parser.add_argument('--benchmark', action='store_true', help='Timing only, no LOSO experiment')
    parser.add_argument('--benchmark-epochs', type=int, default=3)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    if args.seeds or args.max_epochs:
        if not args.run_name and not args.smoke and not args.benchmark:
            parser.error('Use --run-name with custom seeds/epochs to protect the standard run')
    if args.seeds:
        if len(set(args.seeds)) != len(args.seeds): parser.error('Duplicate seeds')
        config['seeds'] = args.seeds
    if args.max_epochs:
        config['training']['max_epochs'] = args.max_epochs
        config['training']['min_epochs'] = min(config['training']['min_epochs'], args.max_epochs)
    if args.smoke:
        config['seeds'] = [11]; config['training'].update(max_epochs=2, min_epochs=1, validation_every=1, checkpoint_every=1)
        config['sampling']['steps'] = 4
    if args.threads < 1 or config['training']['max_epochs'] < 1 or args.benchmark_epochs < 1:
        parser.error('Thread/epoch counts must be positive')
    torch.set_num_threads(args.threads)
    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else args.device
    if device == 'auto': device = 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable in this Python environment. Use the documented CUDA interpreter or --device cpu.')
    if args.benchmark:
        with threadpool_limits(limits=args.threads):
            benchmark(config, args.model, device, args.benchmark_epochs)
        return
    indices = args.fold if args.fold is not None else ([0] if args.smoke else list(range(12)))
    if not indices or len(set(indices)) != len(indices) or any(i < 0 or i >= 12 for i in indices):
        parser.error('Fold indices must be unique integers from 0 to 11')
    run_name = args.run_name or config['run_id'] + '_' + args.model + ('_smoke' if args.smoke else '')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', run_name): parser.error('Invalid run name')
    run = ROOT / 'artifacts' / run_name; run.mkdir(parents=True, exist_ok=True)
    paths = [Path(__file__), args.config, ROOT / 'src/conditional_transformer_flow.py',
        ROOT / 'src/feature_flow.py', ROOT / 'src/fold_preprocessing.py', ROOT / 'src/classic_experiments.py',
        ROOT / 'src/flow_diagnostics.py', ROOT / 'scripts/run_stages_6_7.py', ROOT / 'scripts/finalize_stages_3_5.py',
        ROOT / 'scripts/summarize_feature_transformer.py', ROOT / 'data/processed/workload_3class_eeg_eye_v1.tsv',
        ROOT / 'data/processed/feature_schema_v1.json', ROOT / 'data/splits/nested_loso_v1.json',
        ROOT / 'configs/stages_6_7_v1.json']
    paths += sorted((ROOT / 'artifacts/stages_6_7_v1').glob('loso_sub-*/inner_selection_frozen.json'))
    signature = {str(p.resolve()): sha256(p) for p in paths}
    environment = runtime(device); manifest_path = run / 'run_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['signature'] != signature or manifest['config'] != config or manifest['kind'] != args.model or manifest['runtime'] != environment:
            raise ValueError('Frozen inputs/config/runtime changed. Use a new --run-name.')
    else:
        manifest = {'signature': signature, 'config': config, 'kind': args.model, 'runtime': environment,
                    'created_utc': utc(), 'smoke': args.smoke, 'completed_folds': {}}
    # Exclusive advisory lock; a crashed process may leave it behind. Validate
    # ownership and process existence before replacing a stale lock manually.
    lock = run / 'run.lock'
    try:
        handle = lock.open('x', encoding='utf-8')
    except FileExistsError:
        raise RuntimeError(f'Run lock exists: {lock}. Check recorded PID before removing a stale lock.')
    try:
        with handle: handle.write(str(os.getpid()))
        manifest.update(status='running', last_started_utc=utc(), requested_folds=indices)
        write_json(manifest_path, manifest)
        with threadpool_limits(limits=args.threads):
            for index in indices:
                summary = process_fold(index, run, config, args.model, device)
                manifest['completed_folds'][str(index)] = summary
                write_json(manifest_path, manifest)
        manifest['status'] = 'smoke_complete' if args.smoke else ('complete' if len(manifest['completed_folds']) == 12 else 'partial_complete')
        manifest['finished_utc'] = utc(); write_json(manifest_path, manifest)
        from summarize_feature_transformer import summarize_run
        summarize_run(run)
    except BaseException as exc:
        manifest.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=repr(exc))
        write_json(manifest_path, manifest)
        raise
    finally:
        # Only this process's newly created lock is removed.
        if lock.exists() and lock.read_text() == str(os.getpid()): lock.unlink()


if __name__ == '__main__':
    main()
