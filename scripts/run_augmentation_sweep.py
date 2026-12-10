"""Reuse frozen Transformer checkpoints; add 1..5 synthetic rows per real row.

No generator training. Inner selection uses nine people; final fitting uses eleven.
Every evaluation row is real. Outputs are isolated from the original experiment.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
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

from classic_experiments import classifier, ConditionalGaussian, subject_mean_metrics
from conditional_transformer_flow import build_model, generate_features, training_signature
from prepare_reference_pipeline import sha256
from run_stages_6_7 import load_inputs
from run_feature_transformer import runtime, utc, write_json
from summarize_feature_transformer import interval

SOURCE = ROOT / 'artifacts/feature_transformer_v1_transformer'
ARMS = ['transformer', 'duplicate', 'gaussian_class_subject', 'gaussian_class_subject_eye']
METRICS = ['accuracy', 'balanced_accuracy', 'macro_f1']
RATIOS = [1, 2, 3, 4, 5]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def nested_anchors(n, seed, maximum=5):
    """Each N-row block uses every training condition once, in random order.

    Prefix r*N preserves subject/class counts exactly and contains smaller ratios.
    Repeated conditions get independent initial Gaussian noise in the sampler.
    """
    if n < 1 or maximum < 1:
        raise ValueError('Positive row count and maximum required')
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(n) for _ in range(maximum)])


def audit_partition(fold):
    inner = set(fold['inner_train']['sample_ids'])
    val = set(fold['inner_validation']['sample_ids'])
    outer = set(fold['outer_train']['sample_ids'])
    test = set(fold['outer_test']['sample_ids'])
    if inner & val or outer & test or inner | val != outer:
        raise ValueError('Invalid nested sample partitions')
    si = set(fold['inner_train']['subjects'])
    sv = set(fold['inner_validation']['subjects'])
    so = set(fold['outer_train']['subjects'])
    st = set(fold['outer_test']['subjects'])
    if (len(si), len(sv), len(so), len(st)) != (9, 2, 11, 1):
        raise ValueError('Expected 9/2/11/1 people')
    if si & sv or so & st or si | sv != so:
        raise ValueError('Subject leakage')


def source_audit(splits, source):
    """Verify source files, frozen training IDs and preprocessing before reuse."""
    manifest = read_json(source / 'run_manifest.json')
    if manifest['status'] != 'complete' or manifest['kind'] != 'transformer' or manifest['smoke']:
        raise ValueError('A complete, non-smoke Transformer source is required')
    hashes = {str(source / 'run_manifest.json'): sha256(source / 'run_manifest.json')}
    for path, digest in manifest['signature'].items():
        if sha256(Path(path)) != digest:
            raise ValueError(f'Source input changed: {path}')
        hashes[path] = digest
    counts = []
    for fold in splits['folds']:
        audit_partition(fold)
        directory = source / fold['fold_id']
        result = read_json(directory / 'results.json')
        if result['status'] != 'complete':
            raise ValueError(f'Incomplete source fold: {directory}')
        paths = [directory / 'results.json', directory / 'inner_selection_frozen.json']
        for phase, key in [('inner', 'inner_train'), ('outer', 'outer_train')]:
            ids = fold[key]['sample_ids']
            preprocessing = directory / f'{phase}_preprocessing.joblib'
            if sha256(preprocessing) != result['artifact_sha256'][preprocessing.name]:
                raise ValueError(f'Changed preprocessing: {preprocessing}')
            prep = joblib.load(preprocessing)
            if prep['fit_ids'] != ids:
                raise ValueError('Preprocessing fit IDs do not match frozen split')
            paths.append(preprocessing)
            for seed in manifest['config']['seeds']:
                records = [r for r in result['training'] if r['phase'] == phase and r['seed'] == seed]
                if len(records) != 1 or records[0]['fit_ids'] != ids or records[0]['validation_ids']:
                    raise ValueError('Source generator fit IDs differ from the split')
                paths.append(directory / f'{phase}_seed{seed}.pt')
        for path in paths:
            digest = sha256(path)
            if path.name != 'results.json' and digest != result['artifact_sha256'][path.name]:
                raise ValueError(f'Changed source artifact: {path}')
            hashes[str(path)] = digest
        counts.append({'fold_id': fold['fold_id'], 'test_subject': fold['outer_test']['subjects'][0],
            'inner_real': len(fold['inner_train']['sample_ids']),
            'validation_real': len(fold['inner_validation']['sample_ids']),
            'outer_real': len(fold['outer_train']['sample_ids']),
            'test_real': len(fold['outer_test']['sample_ids']),
            'outer_synthetic_5x': 5 * len(fold['outer_train']['sample_ids']),
            'outer_total_6x': 6 * len(fold['outer_train']['sample_ids'])})
    return manifest, hashes, counts


def load_generator(directory, phase, seed, frame, x, config, device):
    checkpoint = torch.load(directory / f'{phase}_seed{seed}.pt', map_location='cpu', weights_only=False)
    if checkpoint['status'] != 'complete' or checkpoint['config'] != config:
        raise ValueError('Source checkpoint is incomplete or its configuration differs')
    mapping = checkpoint['subject_mapping']
    if set(mapping) != set(frame.participant_id):
        raise ValueError('Generator subject mapping differs from training subjects')
    expected = training_signature('transformer', config, x, frame.class_id.to_numpy(int),
        frame.participant_id.to_numpy(), None, checkpoint['info']['selected_epochs']) + f':{seed}'
    if checkpoint['signature'] != expected:
        raise ValueError('Checkpoint training signature does not match real training data')
    model = build_model('transformer', len(mapping), config).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval().requires_grad_(False)
    return model, mapping


def validate_pool(features, anchors, labels, frame, x, arm, codec):
    n = len(frame)
    if features.shape != (5 * n, 175) or not np.isfinite(features).all():
        raise ValueError('Generated pool has wrong shape or nonfinite features')
    for block in np.reshape(anchors, (5, n)):
        np.testing.assert_array_equal(np.sort(block), np.arange(n))
    np.testing.assert_array_equal(labels, frame.class_id.to_numpy(int)[anchors])
    np.testing.assert_array_equal(features[:, 153:], x[anchors, 153:])
    if arm == 'transformer' and codec.ratio_audit(features)['ratio_max_relative_error'] > 1e-8:
        raise ValueError('Generated spectral ratios are inconsistent')
    if arm == 'duplicate':
        np.testing.assert_array_equal(features, x[anchors])


def get_pool(directory, source, phase, seed, frame, x, prep, config, arm, device):
    path = directory / f'{phase}_{arm}_seed{seed}_pool5x.npz'
    metadata_path = path.with_suffix('.json')
    anchors = nested_anchors(len(frame), seed)
    if metadata_path.exists():
        meta = read_json(metadata_path)
        if sha256(path) != meta['sha256']:
            raise ValueError(f'Changed generated pool: {path}')
        with np.load(path, allow_pickle=False) as saved:
            features = saved['X_generated'].copy()
            np.testing.assert_array_equal(saved['anchor_ids'], np.asarray(frame.index[anchors], str))
            np.testing.assert_array_equal(saved['anchor_indices'], anchors)
            labels = saved['y_generated'].copy()
    else:
        started = time.perf_counter()
        noise_seed = seed + 510000 + (10000 if phase == 'outer' else 0)
        labels = frame.class_id.to_numpy(int)[anchors]
        if arm == 'transformer':
            model, mapping = load_generator(source, phase, seed, frame, x, config, device)
            features, audit = generate_features(model, mapping, x, frame.class_id.to_numpy(int),
                frame.participant_id.to_numpy(), anchors, prep['codec'], noise_seed,
                config['sampling']['steps'], config['sampling']['batch_size'])
            del model
        elif arm == 'duplicate':
            features, audit = x[anchors].copy(), {'control': 'exact repeated real training rows'}
        else:
            gaussian = ConditionalGaussian(153, arm.endswith('_eye')).fit(
                x, frame.participant_id.to_numpy(), frame.class_id.to_numpy(int))
            features, audit = gaussian.generate(x, frame.participant_id.to_numpy(),
                frame.class_id.to_numpy(int), anchors, noise_seed)
        validate_pool(features, anchors, labels, frame, x, arm, prep['codec'])
        temporary = path.with_suffix('.tmp')
        with temporary.open('wb') as handle:
            np.savez_compressed(handle, X_generated=features, y_generated=labels,
                anchor_ids=np.asarray(frame.index[anchors], str), anchor_indices=anchors,
                real_fit_ids=np.asarray(frame.index, str), role=np.array('training_augmentation_only'))
        temporary.replace(path)
        meta = {'phase': phase, 'seed': seed, 'arm': arm, 'noise_seed': noise_seed,
            'real_training_rows': len(frame), 'generated_rows': len(features),
            'seconds': time.perf_counter() - started, 'audit': audit, 'sha256': sha256(path),
            'source_checkpoint': str(source / f'{phase}_seed{seed}.pt') if arm == 'transformer' else None}
        write_json(metadata_path, meta)
    validate_pool(features, anchors, labels, frame, x, arm, prep['codec'])
    return features, labels


def evaluate(directory, phase, model_name, arm, ratio, seed, x, y, target, xt, params, classic):
    name = f'{phase}_{model_name}_{arm}_r{ratio}_s{seed}'
    path = directory / f'{name}.json'
    if path.exists():
        record = read_json(path)
        if record['train_rows'] != len(y) or record['target_ids'] != target.index.tolist():
            raise ValueError('Cached classifier does not match this experiment')
        if record['parameters'] != params or record['y_true'] != target.class_id.tolist():
            raise ValueError('Changed classifier parameters or target labels')
        if record['model_file'] and sha256(directory / record['model_file']) != record['model_sha256']:
            raise ValueError('Saved estimator changed')
        prediction = np.asarray(record['y_pred'])
    else:
        started = time.perf_counter()
        estimator = classifier(model_name, params, classic).fit(x, y)
        prediction = estimator.predict(xt)
        model_file = None
        if phase == 'outer':
            model_file = name + '.joblib'
            temporary = directory / (model_file + '.tmp')
            joblib.dump(estimator, temporary, compress=3)
            temporary.replace(directory / model_file)
            np.testing.assert_array_equal(joblib.load(directory / model_file).predict(xt), prediction)
        record = {'phase': phase, 'model': model_name, 'arm': arm, 'ratio': ratio, 'seed': seed,
            'train_rows': len(y), 'parameters': params, 'target_ids': target.index.tolist(),
            'target_subjects': target.participant_id.tolist(), 'y_true': target.class_id.tolist(),
            'y_pred': prediction.tolist(), 'evaluation_data': 'real_only',
            'model_file': model_file, 'model_sha256': sha256(directory / model_file) if model_file else None,
            'seconds': time.perf_counter() - started}
        record.update(subject_mean_metrics(target.class_id.to_numpy(int), prediction, target.participant_id.to_numpy()))
        write_json(path, record)
    score = subject_mean_metrics(target.class_id.to_numpy(int), prediction, target.participant_id.to_numpy())
    for key, value in score.items():
        if abs(value - record[key]) > 1e-12:
            raise ValueError('Saved classifier metrics differ from real-row predictions')
    return record


def select_ratios(records, models):
    result = {}
    for model in models:
        choices = []
        for ratio in [0] + RATIOS:
            arm = 'real' if ratio == 0 else 'transformer'
            rows = [r for r in records if r['model'] == model and r['ratio'] == ratio and r['arm'] == arm]
            if not rows:
                raise ValueError('Missing inner validation candidate')
            choices.append({'ratio': ratio, **{m: float(np.mean([r[m] for r in rows])) for m in METRICS}})
        choices.sort(key=lambda r: (-r['balanced_accuracy'], -r['macro_f1'], r['ratio']))
        result[model] = {'selected_ratio': choices[0]['ratio'], 'candidates': choices}
    return result


def process_fold(fold, run, source, config, classic, data, seeds, device):
    fid = fold['fold_id']; directory = run / fid
    directory.mkdir(exist_ok=True)
    source = source / fid
    params = read_json(source / 'inner_selection_frozen.json')['classifier_params']
    records = []; started = time.perf_counter()
    for phase, train_key, target_key in [('inner', 'inner_train', 'inner_validation'), ('outer', 'outer_train', 'outer_test')]:
        if phase == 'outer':
            selection = select_ratios(records, classic['models'])
            selection_path = directory / 'inner_selection_frozen.json'
            if selection_path.exists() and read_json(selection_path)['selection'] != selection:
                raise ValueError('Frozen inner selection changed')
            write_json(selection_path, {'selection': selection, 'frozen_utc': utc(),
                'policy': 'Mean inner-person BA across seeds; tie macro-F1, then smaller ratio; test not used.'})
        frame = data.loc[fold[train_key]['sample_ids']]
        target = data.loc[fold[target_key]['sample_ids']]
        prep = joblib.load(source / f'{phase}_preprocessing.joblib')
        if prep['fit_ids'] != frame.index.tolist():
            raise ValueError('Wrong preprocessing role')
        x = prep['preprocessor'].transform(frame); xt = prep['preprocessor'].transform(target)
        y = frame.class_id.to_numpy(int)
        for name in classic['models']:
            records.append(evaluate(directory, phase, name, 'real', 0, 0, x, y, target, xt,
                params[f'fused/{name}'], classic))
        for seed in seeds:
            for arm in ARMS:
                print(f'{fid} {phase} seed={seed} arm={arm}: pool and ratios 1..5', flush=True)
                write_json(directory / 'progress.json', {'utc': utc(), 'phase': phase, 'seed': seed, 'arm': arm})
                generated, labels = get_pool(directory, source, phase, seed, frame, x, prep, config, arm, device)
                for ratio in RATIOS:
                    count = ratio * len(frame)
                    xa = np.concatenate([x, generated[:count]])
                    ya = np.concatenate([y, labels[:count]])
                    for name in classic['models']:
                        records.append(evaluate(directory, phase, name, arm, ratio, seed, xa, ya, target, xt,
                            params[f'fused/{name}'], classic))
    result = {'status': 'complete', 'fold_id': fid, 'seconds_this_invocation': time.perf_counter() - started,
        'selection': selection, 'records': records,
        'artifact_sha256': {p.name: sha256(p) for p in directory.iterdir()
                            if p.is_file() and p.name not in ['results.json', 'progress.json'] and p.suffix != '.tmp'}}
    write_json(directory / 'results.json', result)
    return result


def aggregate(table, keys):
    output = []
    for group, rows in table.groupby(keys, sort=True):
        group = group if isinstance(group, tuple) else (group,)
        item = dict(zip(keys, group)); item['test_subjects'] = len(rows)
        for metric in METRICS:
            vals = rows[metric].to_numpy()
            item[metric + '_mean'] = float(vals.mean())
            item[metric + '_sd'] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.
            item[metric + '_ci95_low'], item[metric + '_ci95_high'] = interval(vals)
        output.append(item)
    return pd.DataFrame(output)


def summarize(run, completed):
    report = ROOT / 'reports' / run.name; report.mkdir(parents=True, exist_ok=True)
    rows = []; predictions = []
    validation = {'status': 'PASS', 'folds': len(completed), 'test_data': 'real_only',
                  'generator_training_performed': False, 'outer_estimator_replays_on_creation': 0}
    for result in completed:
        directory = run / result['fold_id']
        for name, digest in result['artifact_sha256'].items():
            if sha256(directory / name) != digest:
                raise ValueError(f'Changed sweep artifact: {directory / name}')
        for r in result['records']:
            if r['phase'] != 'outer':
                continue
            row = {'fold_id': result['fold_id'], **{k: r[k] for k in ['model', 'arm', 'ratio', 'seed'] + METRICS}}
            rows.append(row)
            validation['outer_estimator_replays_on_creation'] += 1
            for sid, subject, yt, yp in zip(r['target_ids'], r['target_subjects'], r['y_true'], r['y_pred']):
                predictions.append({**{k: row[k] for k in ['fold_id', 'model', 'arm', 'ratio', 'seed']},
                    'sample_id': sid, 'participant_id': subject, 'y_true': yt, 'y_pred': yp, 'data_origin': 'real'})
    raw = pd.DataFrame(rows)
    per_subject = raw.groupby(['fold_id', 'model', 'arm', 'ratio'], as_index=False)[METRICS].mean()
    fixed = aggregate(per_subject, ['model', 'arm', 'ratio'])
    selected_rows = []
    for result in completed:
        for model, choice in result['selection'].items():
            ratio = choice['selected_ratio']
            # At ratio zero every matched arm uses the identical real-only model.
            for arm in ['real'] + ARMS:
                subset = [r for r in result['records'] if r['phase'] == 'outer' and r['model'] == model
                    and r['arm'] == ('real' if ratio == 0 or arm == 'real' else arm)
                    and r['ratio'] == (0 if ratio == 0 or arm == 'real' else ratio)]
                selected_rows.append({'fold_id': result['fold_id'], 'model': model, 'arm': arm,
                    'selected_ratio': ratio, **{m: float(np.mean([r[m] for r in subset])) for m in METRICS}})
    selected = pd.DataFrame(selected_rows)
    selected_summary = aggregate(selected, ['model', 'arm'])
    comparisons = []
    for model in raw.model.unique():
        part = selected[selected.model == model].pivot(index='fold_id', columns='arm', values='balanced_accuracy')
        for control in ['real', 'duplicate', 'gaussian_class_subject', 'gaussian_class_subject_eye']:
            delta = (part.transformer - part[control]).to_numpy()
            low, high = interval(delta)
            comparisons.append({'model': model, 'control': control, 'delta_ba': float(delta.mean()),
                'ci95_low': low, 'ci95_high': high, 'subjects_improved': int((delta > 0).sum()),
                'interpretation': 'Exploratory subject bootstrap; overlapping training folds; no refitting in bootstrap.'})
    for name, table in [('fixed_ratio_summary', fixed), ('per_subject', per_subject), ('per_seed', raw),
                        ('selected_summary', selected_summary), ('selected_per_subject', selected),
                        ('paired_selected_comparisons', pd.DataFrame(comparisons)),
                        ('all_outer_predictions', pd.DataFrame(predictions))]:
        table.to_csv(report / f'{name}.tsv', sep='\t', index=False)
    write_json(report / 'validation.json', validation)
    write_json(report / 'results_summary.json', {'fixed_ratios': fixed.to_dict('records'),
        'validation_selected': selected_summary.to_dict('records'), 'paired': comparisons, 'validation': validation})
    lines = ['گزارش افزایش داده با مولد Transformer موجود',
        f'تعداد Fold کامل: {len(completed)}؛ هر seed ابتدا درون فرد میانگین می‌شود، سپس افراد وزن برابر دارند.',
        'نسبت r یعنی r برابر مصنوعی، به‌علاوه تمام داده واقعی آموزش؛ مجموع (r+1) برابر.',
        'تست و validation فقط واقعی‌اند. مولد دوباره آموزش داده نشده است.',
        'پارامترهای SVM و RF همان انتخاب داخلی قبلی‌اند؛ برای هر نسبت دوباره تنظیم نشده‌اند.',
        'مدل داخلی ۹ فرد را دیده؛ مدل نهایی ۱۱ فرد غیرتست را دیده است.',
        'نتایج ثابت ۱ تا ۵ گزارش توصیفی‌اند؛ انتخاب نسبت فقط از validation داخلی است.',
        'این گسترش روی مجموعه‌ای که قبلاً نتایجش دیده شده اکتشافی است.', '', 'داده واقعی و Transformer؛ درصد:']
    for row in fixed.to_dict('records'):
        if row['arm'] in ['real', 'transformer']:
            lines.append(f"{row['model']} | {row['arm']} | r={row['ratio']} | Accuracy={100*row['accuracy_mean']:.2f} | BA={100*row['balanced_accuracy_mean']:.2f} | Macro-F1={100*row['macro_f1_mean']:.2f}")
    lines.extend(['', 'کنترل‌های تکرار و دو Gaussian در جدول‌های همراه ثبت شده‌اند.',
        'اعداد مقاله با این پروتکل و ترکیب دو مدالیته مستقیماً قابل مقایسه نیستند.'])
    (report / 'completion_report_fa.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--fold', type=int, nargs='+')
    parser.add_argument('--smoke', action='store_true', help='Separate outputs: one fold, seed 11, full sampling and all ratios')
    parser.add_argument('--check-only', action='store_true', help='Verify frozen source and counts; no generation or classifier fitting')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--rf-jobs', type=int, default=4, help='Parallel tree workers; no change to tree count or random seeds')
    args = parser.parse_args()
    if args.threads < 1 or args.rf_jobs < 1:
        parser.error('Positive thread count required')
    torch.set_num_threads(args.threads)
    classic, _, splits, data = load_inputs()
    classic['rf_jobs_per_worker'] = args.rf_jobs
    source_manifest, signature, counts = source_audit(splits, SOURCE)
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable; use the documented interpreter')
    environment = runtime(args.device)
    if environment['packages'] != source_manifest['runtime']['packages']:
        raise ValueError('Use the original CUDA Python environment; package versions differ')
    setup = ROOT / 'reports/augmentation_sweep_setup'; setup.mkdir(parents=True, exist_ok=True)
    write_json(setup / 'source_validation.json', {'status': 'PASS', 'source': str(SOURCE),
        'source_files_checked': len(signature), 'folds': counts, 'generator_training_performed': False})
    if args.check_only:
        print(json.dumps({'status': 'PASS', 'folds': counts}, indent=2)); return
    indices = args.fold if args.fold is not None else ([0] if args.smoke else list(range(12)))
    if not indices or len(set(indices)) != len(indices) or any(i not in range(12) for i in indices):
        parser.error('Fold indices must be unique and between 0 and 11')
    if args.smoke and indices != [0]:
        parser.error('Smoke uses fold 0 only')
    name = 'augmentation_sweep_1to5_v1' + ('_smoke' if args.smoke else '')
    run = ROOT / 'artifacts' / name; run.mkdir(parents=True, exist_ok=True)
    signature[str(Path(__file__).resolve())] = sha256(Path(__file__))
    seeds = [11] if args.smoke else [11, 22, 33]
    frozen = {'signature': signature, 'runtime': environment, 'seeds': seeds, 'ratios': RATIOS,
        'arms': ARMS, 'generator_training': False, 'smoke': args.smoke,
        'rf_jobs': args.rf_jobs, 'classifier_policy': 'frozen_stage6_parameters'}
    manifest_path = run / 'run_manifest.json'
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest['frozen'] != frozen:
            raise ValueError('Sweep code, source or environment changed; refusing to mix results')
    else:
        manifest = {'created_utc': utc(), 'frozen': frozen, 'completed_folds': {}}
    lock = run / 'run.lock'
    try:
        handle = lock.open('x', encoding='utf-8')
    except FileExistsError:
        raise RuntimeError(f'Run already locked: {lock}. Verify its PID before removing a stale lock.')
    try:
        with handle:
            handle.write(str(os.getpid()))
        manifest.update(status='running', last_started_utc=utc())
        write_json(manifest_path, manifest)
        with threadpool_limits(limits=args.threads):
            for index in indices:
                fold = splits['folds'][index]; path = run / fold['fold_id'] / 'results.json'
                if path.exists():
                    result = read_json(path)
                    for filename, digest in result['artifact_sha256'].items():
                        if sha256(path.parent / filename) != digest:
                            raise ValueError(f'Completed output changed: {filename}')
                else:
                    result = process_fold(fold, run, SOURCE, source_manifest['config'], classic, data, seeds, args.device)
                manifest['completed_folds'][str(index)] = {'fold_id': fold['fold_id'], 'results_sha256': sha256(path)}
                write_json(manifest_path, manifest)
            completed = []
            for index, record in manifest['completed_folds'].items():
                path = run / record['fold_id'] / 'results.json'
                if sha256(path) != record['results_sha256']:
                    raise ValueError('Changed completed-fold summary')
                completed.append(read_json(path))
            report = summarize(run, completed)
        manifest.update(status='smoke_complete' if args.smoke else ('complete' if len(completed) == 12 else 'partial_complete'), finished_utc=utc())
        manifest.pop('error', None)
        write_json(manifest_path, manifest)
        print(f'Completed {len(completed)} fold(s). Report: {report}', flush=True)
    except BaseException as exc:
        manifest.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=repr(exc))
        write_json(manifest_path, manifest)
        raise
    finally:
        if lock.exists() and lock.read_text() == str(os.getpid()):
            lock.unlink()


if __name__ == '__main__':
    main()
