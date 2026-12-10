"""Extend frozen within-person medium FM pools to 10N; never retrain a generator.

The default command runs generation, classical evaluation, readback and reporting.
--phase preflight is read-only: no sampling, fitting or output run is started.
GPU generation exits before torch-free CPU evaluation starts, limiting RAM usage.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/within_medium_fm_10x_v1.json'
PARENT = ROOT / 'artifacts/within_medium_fm_v1'
RUN = ROOT / 'artifacts/within_medium_fm_10x_v1'
REPORT = ROOT / 'reports/within_medium_fm_10x_v1'
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(variable, '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(ROOT / 'src'))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def frozen_inputs(write=False):
    config = read_json(CONFIG)
    parent = read_json(PARENT / 'frozen_manifest.json')
    assert read_json(PARENT / 'completion.json')['status'] == 'complete'
    assert read_json(ROOT / 'reports/within_medium_fm_v1/independent_audit.json')['status'] == 'PASS'
    assert config['parent_run'] == parent['config']['run_id']
    assert config['seeds'] == parent['config']['seeds']
    assert config['protocols'] == parent['config']['protocols']
    assert config['new_ratios'] == list(range(4, config['max_ratio'] + 1))
    hashes = dict(parent['hashes'])
    baseline = read_json(ROOT / 'artifacts/within_subject_v1/run_manifest.json')
    hashes.update(baseline['config']['hashes'])
    for plan in parent['plans']:
        old = PARENT / plan['protocol'] / plan['participant_id']
        generation = read_json(old / 'generation_complete.json')
        hashes.update({str(old / name): digest for name, digest in generation['hashes'].items()})
        for phase in ('inner', 'outer'):
            path = old / phase / 'classification_complete.json'
            hashes[str(path)] = sha256(path)
    for path in [CONFIG, Path(__file__), ROOT / 'scripts/evaluate_medium_light.py',
                 ROOT / 'scripts/report_within_medium_fm.py', ROOT / 'src/medium_selection.py',
                 PARENT / 'frozen_manifest.json', PARENT / 'completion.json',
                 ROOT / 'reports/within_medium_fm_v1/independent_audit.json']:
        hashes[str(path)] = sha256(path)
    for path, digest in hashes.items():
        if sha256(path) != digest:
            raise ValueError('Frozen input changed: ' + path)
    result = {'config': config, 'parent_config': parent['config'],
              'plans': parent['plans'], 'hashes': hashes}
    destination = RUN / 'frozen_manifest.json'
    if destination.exists():
        if read_json(destination) != result:
            raise ValueError('This sweep has already been frozen with different inputs')
    elif write:
        write_json(destination, result)
    return result


def extension_anchors(n, seed, blocks=7):
    import numpy as np
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(n) for _ in range(blocks)])


def check_pool(pool, old_pool, fit, evaluation_ids, columns, pre, codec, max_ratio):
    import numpy as np
    import pandas as pd
    n = len(fit)
    assert pool['fit_ids'].tolist() == fit.index.tolist()
    assert pool['columns'].tolist() == columns
    anchors = pool['anchor_indices']
    assert len(anchors) == max_ratio * n
    np.testing.assert_array_equal(np.bincount(anchors, minlength=n), np.full(n, max_ratio))
    for block in range(max_ratio):
        np.testing.assert_array_equal(np.sort(anchors[block*n:(block+1)*n]), np.arange(n))
    for field in ('fm', 'gaussian', 'anchor_indices', 'anchor_ids', 'labels'):
        np.testing.assert_array_equal(pool[field][:3*n], old_pool[field])
    np.testing.assert_array_equal(pool['anchor_ids'], fit.index.to_numpy(str)[anchors])
    np.testing.assert_array_equal(pool['labels'], fit.class_id.to_numpy(int)[anchors])
    assert set(pool['anchor_ids']).isdisjoint(evaluation_ids)
    max_error = 0.
    for arm in ('fm', 'gaussian'):
        assert pool[arm].shape == (max_ratio*n, len(columns))
        assert np.isfinite(pool[arm][:, :153]).all()
        np.testing.assert_array_equal(pool[arm][:, 153:], fit[columns].to_numpy()[anchors, 153:])
        error = codec.ratio_audit(pre.transform(pd.DataFrame(pool[arm], columns=columns)))['ratio_max_relative_error']
        assert error < 1e-9
        max_error = max(max_error, error)
    return {'status': 'PASS', 'synthetic_rows_per_arm': len(anchors),
            'old_3x_prefix_unchanged': True, 'max_ratio_error': max_error}


def generate(frozen):
    import joblib
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    from run_within_subject import load_data, partition_audit
    from classic_experiments import ConditionalGaussian
    from conditional_transformer_flow import generate_features
    from feature_flow import FeatureFlow

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use the existing eeg-gaze-conditioned-diffusion environment.')
    torch.set_num_threads(1)
    schema, six, three = load_data()
    columns = schema['features']['fused']
    config = frozen['config']
    records = []
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        for plan in frozen['plans']:
            frame = six if plan['protocol'] == 'six_seconds_trial80' else three
            for phase in ('inner', 'outer'):
                fit_ids = plan['inner_fit_ids'] if phase == 'inner' else plan['train_ids']
                eval_ids = plan['validation_ids'] if phase == 'inner' else plan['test_ids']
                fit = frame.loc[fit_ids]
                split = partition_audit(fit, frame.loc[eval_ids])
                assert split['shared_trial_count'] == split['test_windows_overlapping_train_time_count'] == 0
                old_root = PARENT / plan['protocol'] / plan['participant_id'] / phase
                saved_pre = joblib.load(old_root / 'generator_preprocessing.joblib')
                assert saved_pre['fit_ids'] == fit_ids
                pre, codec = saved_pre['preprocessor'], saved_pre['codec']
                x = pre.transform(fit)
                y = fit.class_id.to_numpy(int)
                subjects = fit.participant_id.to_numpy()
                for seed in config['seeds']:
                    old = old_root / f'seed{seed}'
                    dest = RUN / plan['protocol'] / plan['participant_id'] / phase / f'seed{seed}'
                    done = dest / 'generation.json'
                    with np.load(old / 'pools.npz') as values:
                        prefix = {key: values[key] for key in values.files}
                    if done.exists():
                        info = read_json(done)
                        assert sha256(dest / 'pools.npz') == info['pool_sha256']
                        with np.load(dest / 'pools.npz') as pool:
                            check_pool(pool, prefix, fit, eval_ids, columns, pre, codec, config['max_ratio'])
                        records.append(info)
                        continue
                    tick = time.perf_counter()
                    checkpoint = torch.load(old / 'generator.pt', map_location='cpu', weights_only=False)
                    assert checkpoint['status'] == 'complete'
                    assert checkpoint['config'] == frozen['parent_config']
                    assert checkpoint['info']['n_fit'] == len(fit)
                    assert checkpoint['subject_mapping'] == {plan['participant_id']: 1}
                    model = FeatureFlow(1, checkpoint['config']).to('cuda').eval()
                    model.load_state_dict(checkpoint['state_dict'])
                    model.requires_grad_(False)
                    tail = extension_anchors(len(fit), seed + config['anchor_seed_offset'], config['max_ratio'] - 3)
                    transformed, flow_audit = generate_features(
                        model, checkpoint['subject_mapping'], x, y, subjects, tail, codec,
                        seed + config['flow_seed_offset'], **frozen['parent_config']['sampling'])
                    raw = pre.inverse_transform(transformed)
                    raw[:, 153:] = fit[columns].to_numpy()[tail, 153:]
                    reduced = np.concatenate([codec.encode(x), x[:, 153:]], axis=1)
                    gaussian = ConditionalGaussian(138, True).fit(reduced, subjects, y)
                    sampled, gaussian_audit = gaussian.generate(
                        reduced, subjects, y, tail, seed + config['gaussian_seed_offset'])
                    decoded, repair = codec.decode(sampled[:, :138], x[tail])
                    graw = pre.inverse_transform(decoded)
                    graw[:, 153:] = fit[columns].to_numpy()[tail, 153:]
                    pool = dict(prefix)
                    for field, extra in [('fm', raw), ('gaussian', graw), ('anchor_indices', tail),
                                         ('anchor_ids', fit.index.to_numpy(str)[tail]), ('labels', y[tail])]:
                        pool[field] = np.concatenate([prefix[field], extra])
                    audit = check_pool(pool, prefix, fit, eval_ids, columns, pre, codec, config['max_ratio'])
                    dest.mkdir(parents=True, exist_ok=True)
                    temporary = dest / 'pools.tmp.npz'
                    np.savez_compressed(temporary, **pool)
                    temporary.replace(dest / 'pools.npz')
                    with np.load(dest / 'pools.npz') as replay:
                        check_pool(replay, prefix, fit, eval_ids, columns, pre, codec, config['max_ratio'])
                    info = {'protocol': plan['protocol'], 'participant_id': plan['participant_id'],
                            'phase': phase, 'seed': seed, 'fit_ids': fit_ids, 'evaluation_ids': eval_ids,
                            'checkpoint': str(old / 'generator.pt'), 'checkpoint_sha256': sha256(old / 'generator.pt'),
                            'pool_sha256': sha256(dest / 'pools.npz'), 'new_rows_per_arm': len(tail),
                            'seconds': time.perf_counter() - tick, 'audit': audit,
                            'fm': flow_audit, 'gaussian': {**gaussian_audit, **repair}}
                    write_json(done, info)
                    records.append(info)
                    print(f"GENERATED {len(records)}/144 {plan['protocol']} {plan['participant_id']} {phase} seed{seed}", flush=True)
                    del model, checkpoint
    write_json(RUN / 'generation_complete.json', {'status': 'complete', 'new_neural_fits': 0,
        'seconds': time.perf_counter() - started, 'records': records})


def light_namespace():
    import evaluate_medium_light as light
    assert 'torch' not in sys.modules
    namespace = dict(vars(light))
    namespace['RUN'] = RUN
    source = ROOT / 'scripts/run_within_medium_fm.py'
    parent = read_json(PARENT / 'frozen_manifest.json')
    assert sha256(source) == parent['hashes'][str(source)]
    nodes = [node for node in ast.parse(source.read_text(encoding='utf-8')).body
             if isinstance(node, ast.FunctionDef) and node.name in ('directory', 'write_json', 'evaluate_phase')]
    assert len(nodes) == 3
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace


def audit_classifiers(plan, phase, result, ns):
    import joblib
    import numpy as np
    from sklearn.metrics import confusion_matrix
    schema, six, three = ns['load_data']()
    frame = six if plan['protocol'] == 'six_seconds_trial80' else three
    fit_ids = plan['inner_fit_ids'] if phase == 'inner' else plan['train_ids']
    eval_ids = plan['validation_ids'] if phase == 'inner' else plan['test_ids']
    target = frame.loc[eval_ids]
    root = RUN / plan['protocol'] / plan['participant_id'] / phase
    config = read_json(CONFIG)
    assert len(result['records']) == 3 * (1 + len(config['arms']) * len(config['seeds']) * len(config['new_ratios']))
    old = read_json(PARENT / plan['protocol'] / plan['participant_id'] / phase / 'classification_complete.json')
    old_real = {r['classifier']: r for r in old['records'] if r['arm'] == 'real'}
    transforms = {}
    for name, digest in result['hashes'].items():
        assert sha256(root / name) == digest
    for record in result['records']:
        assert record['fit_ids'] == fit_ids and record['evaluation_ids'] == eval_ids
        assert set(fit_ids).isdisjoint(eval_ids) and record['evaluation_data'] == 'real_only'
        assert record['n_synthetic'] == int(len(fit_ids) * record['ratio'] + .5)
        assert record['n_total'] == len(fit_ids) + record['n_synthetic']
        truth = target.class_id.to_numpy(int)
        np.testing.assert_array_equal(record['y_true'], truth)
        pred = record['y_pred']
        if phase == 'outer':
            name = record['classifier']
            if name not in transforms:
                saved = joblib.load(root / f'{name}_classifier_preprocessing.joblib')
                assert saved['fit_ids'] == fit_ids
                transforms[name] = saved['preprocessing'].transform(target[schema['features']['fused']].to_numpy())
            pred = joblib.load(root / record['model_file']).predict(transforms[name])
            np.testing.assert_array_equal(pred, record['y_pred'])
        measured = ns['metrics'](truth, pred)
        np.testing.assert_array_equal(confusion_matrix(truth, pred, labels=[0, 1, 2]), record['confusion_matrix'])
        for metric in ('accuracy', 'balanced_accuracy', 'macro_f1'):
            assert abs(measured[metric] - record[metric]) < 1e-12
        if record['arm'] == 'real':
            np.testing.assert_array_equal(record['y_pred'], old_real[record['classifier']]['y_pred'])
    return {'status': 'PASS', 'records': len(result['records']),
            'outer_estimators_replayed': len(result['records']) if phase == 'outer' else 0}


def evaluate_one(plan, phase, config):
    from threadpoolctl import threadpool_limits
    ns = light_namespace()
    eval_config = {**config, 'ratios': config['new_ratios']}
    with threadpool_limits(limits=1):
        result = ns['evaluate_phase'](plan, phase, eval_config)
        audit = audit_classifiers(plan, phase, result, ns)
    write_json(RUN / plan['protocol'] / plan['participant_id'] / phase / 'readback_audit.json', audit)
    return {'protocol': plan['protocol'], 'participant_id': plan['participant_id'], 'phase': phase, **audit}


def evaluate(frozen, jobs):
    assert read_json(RUN / 'generation_complete.json')['status'] == 'complete'
    # Recheck every generated pool before any classifier is fitted.
    for record in read_json(RUN / 'generation_complete.json')['records']:
        path = RUN / record['protocol'] / record['participant_id'] / record['phase'] / f"seed{record['seed']}" / 'pools.npz'
        assert sha256(path) == record['pool_sha256']
    start = time.perf_counter()
    audits = []
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        futures = [workers.submit(evaluate_one, p, phase, frozen['config'])
                   for p in frozen['plans'] for phase in ('inner', 'outer')]
        for future in as_completed(futures):
            audit = future.result()
            audits.append(audit)
            print(f"EVALUATED_AND_CHECKED {len(audits)}/48 {audit['protocol']} {audit['participant_id']} {audit['phase']}", flush=True)
    write_json(REPORT / 'independent_audit.json', {'status': 'PASS', 'phase_audits': audits,
        'new_classifiers': sum(a['records'] for a in audits),
        'outer_estimators_replayed': sum(a['outer_estimators_replayed'] for a in audits),
        'generation_pools_checked': 144, 'source_hashes_verified': len(frozen['hashes']),
        'seconds': time.perf_counter() - start, 'workers': jobs,
        'scope': 'New pool structure/provenance and new classifier predictions; reused <=3x records were frozen and previously audited.'})


def report(frozen):
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon
    from medium_selection import exact_ratio
    ns = light_namespace()
    namespace = {**ns, 'np': np, 'pd': pd, 'wilcoxon': wilcoxon, 'write_json': write_json}
    source = ROOT / 'scripts/report_within_medium_fm.py'
    nodes = [node for node in ast.parse(source.read_text(encoding='utf-8')).body
             if isinstance(node, ast.FunctionDef) and node.name in ('paired', 'holm', 'export_datasets')]
    assert len(nodes) == 3
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
    assert read_json(REPORT / 'independent_audit.json')['status'] == 'PASS'
    config = frozen['config']
    rows, selected = [], []
    for p in frozen['plans']:
        combined = {}
        for phase in ('inner', 'outer'):
            suffix = Path(p['protocol']) / p['participant_id'] / phase / 'classification_complete.json'
            old = read_json(PARENT / suffix)['records']
            new = read_json(RUN / suffix)['records']
            combined[phase] = [r for r in old if r['arm'] != 'real'] + new
            keys = {(r['classifier'], r['arm'], r['seed'], r['ratio']) for r in combined[phase]}
            assert len(keys) == len(combined[phase]) == 300
        rows.extend(combined['outer'])
        for classifier in ('logreg', 'svm', 'rf'):
            for arm in config['arms']:
                ratio, scores = exact_ratio(combined['inner'], classifier, arm)
                chosen = [r for r in combined['outer'] if r['classifier'] == classifier and
                          r['arm'] == ('real' if ratio == 0 else arm) and r['ratio'] == ratio]
                assert len(chosen) == (1 if ratio == 0 else 3)
                selected.append({'protocol': p['protocol'], 'participant_id': p['participant_id'],
                    'classifier': classifier, 'arm': arm, 'selected_ratio': ratio, 'inner_exact_BA': scores,
                    **{m: float(np.mean([r[m] for r in chosen])) for m in ('accuracy', 'balanced_accuracy', 'macro_f1')}})
    df = pd.DataFrame(rows)
    metrics = ['accuracy', 'balanced_accuracy', 'macro_f1']
    per = df.groupby(['protocol', 'classifier', 'arm', 'ratio', 'participant_id'], as_index=False)[metrics].mean()
    summary = per.groupby(['protocol', 'classifier', 'arm', 'ratio'], as_index=False)[metrics].mean()
    pairs = []
    for (protocol, classifier), base in per.groupby(['protocol', 'classifier']):
        for ratio in config['all_ratios']:
            fm = base[(base.arm == 'fm') & (base.ratio == ratio)].set_index('participant_id').sort_index()
            for reference in ('real', 'duplicate', 'gaussian'):
                ref = base[(base.arm == reference) & (base.ratio == (0 if reference == 'real' else ratio))].set_index('participant_id').sort_index()
                assert fm.index.equals(ref.index) and len(fm) == 12
                pairs.append({'protocol': protocol, 'classifier': classifier, 'ratio': ratio, 'reference': reference,
                              **namespace['paired'](fm.balanced_accuracy, ref.balanced_accuracy)})
    for reference in ('real', 'duplicate', 'gaussian'):
        namespace['holm']([p for p in pairs if p['reference'] == reference])
    selected_pairs = []
    selected_df = pd.DataFrame(selected)
    for (protocol, classifier), group in selected_df[selected_df.arm == 'fm'].groupby(['protocol', 'classifier']):
        fm = group.set_index('participant_id').sort_index()
        real = per[(per.protocol == protocol) & (per.classifier == classifier) & (per.arm == 'real')].set_index('participant_id').sort_index()
        assert fm.index.equals(real.index)
        selected_pairs.append({'protocol': protocol, 'classifier': classifier,
                               **namespace['paired'](fm.balanced_accuracy, real.balanced_accuracy)})
    namespace['holm'](selected_pairs)
    REPORT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(REPORT / 'summary.tsv', sep='\t', index=False)
    per.to_csv(REPORT / 'per_subject.tsv', sep='\t', index=False)
    selected_df.to_csv(REPORT / 'selected_ratios.tsv', sep='\t', index=False)
    write_json(REPORT / 'results.json', {'status': 'complete', 'summary': summary.to_dict('records'), 'selected': selected})
    write_json(REPORT / 'paired_comparisons.json', {'fixed_ratios': pairs, 'selected_ratio': selected_pairs,
        'statistics': 'Average seeds within subject, then 12 subjects equally. Paired bootstrap 10000 draws. Holm over 66 comparisons per reference; selected FM separate six-test family. Exact rational inner BA selects ratio; ties prefer smaller ratio. Exploratory reused test cohort.'})
    exports = namespace['export_datasets']({**config, 'ratios': config['export_ratios']}, frozen['plans'])
    lines = ['FROZEN MEDIUM FM: 0.5x THROUGH 10x SYNTHETIC/REAL SWEEP', '',
        'No neural retraining. Inner and outer checkpoints reused separately.',
        'Original synthetic 3N prefixes preserved exactly; ratios <=3 reuse earlier classifier results.',
        'New ratios 4,5,6,7,8,9,10. Real test/validation only; grouped parent trials; EEG+eye, no ECG.',
        'LR, SVM and RF; three seeds; real-only, duplication and Gaussian controls.',
        'Means: seed-average within person, then 12 people equally. Ratio10 = N real + 10N synthetic.',
        'Prior outer cohort already examined. Results are exploratory; fixed-ratio test maxima do not select a ratio.', '',
        'Protocol | Classifier | Synthetic/real | Accuracy | Balanced accuracy | Macro-F1']
    for r in summary[summary.arm.isin(['real', 'fm'])].sort_values(['protocol', 'classifier', 'ratio']).itertuples():
        lines.append(f'{r.protocol} | {r.classifier} | {r.ratio:g} | {100*r.accuracy:.2f} | {100*r.balanced_accuracy:.2f} | {100*r.macro_f1:.2f}')
    lines.extend(['', 'VALIDATION-SELECTED FM VERSUS REAL (percentage points)'])
    for p in selected_pairs:
        lines.append(f"{p['protocol']} {p['classifier']}: {p['difference_pp']:+.2f}, CI {p['ci95_pp']}, Holm p={p['holm_p']:.4f}")
    lines.extend(['', 'Full fixed-ratio paired intervals and control comparisons: paired_comparisons.json.',
        'Paper reference: https://www.mdpi.com/2306-5354/13/7/820',
        'Paper 6s fused RF BA63.5%; 3s overlap EEG-only LR BA71.8%. Different modalities/cohort/preprocessing; 3s trial grouping differs. Descriptive comparison only.',
        'Independent readback: PASS. Six exported 10x mixed datasets; all ratios available as prefixes of pools.npz.'])
    (REPORT / 'completion_report_en.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write_json(RUN / 'completion.json', {'status': 'complete', 'new_neural_fits': 0,
        'ratios': config['all_ratios'], 'new_ratios': config['new_ratios'], 'new_classifier_fits': 9216,
        'reused_classifier_score_records': 5184, 'outer_estimators_replayed': 4608,
        'exports': len(exports), 'finished_utc': datetime.now(timezone.utc).isoformat()})
    print('COMPLETE. Report:', REPORT / 'completion_report_en.txt', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['preflight', 'generate', 'evaluate', 'report', 'all'], default='all')
    parser.add_argument('--jobs', type=int, choices=[1, 2, 3, 4], default=2)
    args = parser.parse_args()
    frozen = frozen_inputs(write=args.phase != 'preflight')
    if args.phase == 'preflight':
        counts = {}
        for protocol in frozen['config']['protocols']:
            n = sum(len(p['train_ids']) for p in frozen['plans'] if p['protocol'] == protocol)
            counts[protocol] = {'real_train': n, 'synthetic_10x': 10*n, 'total_train': 11*n}
        print(json.dumps({'status': 'READY', 'no_generation_or_fitting_started': True,
            'inputs_verified': len(frozen['hashes']), 'reused_checkpoints': 144,
            'new_classifier_fits': 9216, 'counts_per_seed': counts}, indent=2))
        return
    if args.phase == 'all':
        for phase in ('generate', 'evaluate', 'report'):
            subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), '--phase', phase,
                            '--jobs', str(args.jobs)], cwd=ROOT, check=True)
    elif args.phase == 'generate':
        generate(frozen)
    elif args.phase == 'evaluate':
        evaluate(frozen, args.jobs)
    else:
        report(frozen)


if __name__ == '__main__':
    main()
