"""Validate saved outputs independently and summarize the fixed experiment."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import torch
from threadpoolctl import threadpool_limits
from classic_experiments import classifier, metrics, matching_anchors, subject_mean_metrics
from feature_flow import FeatureFlow, generate
from fold_preprocessing import FoldPreprocessor
from prepare_reference_pipeline import sha256, write_json
from run_stages_6_7 import load_inputs
from run_stages_8_10 import RUN, REPORT, CONFIG
from summarize_stages_6_7 import summarize, mean_interval, METRICS


def save(frame, name):
    frame.to_csv(REPORT / name, sep='\t', index=False, float_format='%.12g')


def ratio_identity_audit(raw, columns):
    """Descriptive audit only, matching stage4's ratios of relative band powers."""
    index = {name: i for i, name in enumerate(columns)}
    errors = []
    for roi in ['central', 'frontal', 'occipital', 'parietal', 'temporal']:
        for numerator, denominator in [('theta', 'alpha'), ('theta', 'beta'), ('alpha', 'beta')]:
            a = raw[:, index[f'eeg_rel_{numerator}_{roi}']]
            b = raw[:, index[f'eeg_rel_{denominator}_{roi}']]
            reported = raw[:, index[f'eeg_ratio_{numerator}_{denominator}_{roi}']]
            valid = np.isfinite(a) & np.isfinite(b) & np.isfinite(reported) & (a > 0) & (b > 0)
            expected = a[valid] / b[valid]
            errors.extend((np.abs(reported[valid] - expected) / np.maximum(np.abs(expected), 1e-12)).tolist())
    return {'ratio_cells_checked': len(errors), 'median_relative_identity_error': float(np.median(errors)),
            'fraction_ratio_cells_error_over_1pct': float((np.asarray(errors) > .01).mean())}


def validate(config, classic, schema, splits, data, results, partial=False):
    torch.set_num_threads(1)
    manifest = json.loads((RUN / 'run_manifest.json').read_text())
    if not partial:
        assert manifest['status'] == 'complete' and len(manifest['completed_folds']) == 12
    assert not manifest['failed_folds']
    for path, digest in manifest['signature'].items():
        assert sha256(ROOT / path) == digest, path
    checks = {'checkpoints': 0, 'augmentation_files': 0, 'diagnostic_files': 0,
              'classifier_replays': 0, 'generation_replays': 0, 'independent_refits': 0}
    predictions = []
    for fold, result in zip(splits['folds'], results):
        fid = fold['fold_id']; directory = RUN / fid
        assert result['status'] == 'complete' and result['fold_id'] == fid
        for path, digest in result['artifact_sha256'].items():
            assert sha256(directory / path) == digest, (fid, path)
        base = ROOT / 'artifacts/stages_6_7_v1' / fid
        pre = joblib.load(base / 'fused_preprocessors.joblib')
        phases = {'early': fold['generator_early_stopping']['train_ids'],
                  'inner': fold['inner_train']['sample_ids'], 'outer': fold['outer_train']['sample_ids']}
        for record in result['training']:
            phase, seed = record['phase'], record['seed']
            assert record['fit_ids'] == phases[phase]
            assert not set(record['fit_ids']) & set(fold['outer_test']['sample_ids'])
            if phase == 'early':
                assert record['validation_ids'] == fold['generator_early_stopping']['validation_ids']
                assert not set(record['fit_ids']) & set(record['validation_ids'])
                val = [row for row in record['history'] if 'validation_loss' in row]
                assert record['selected_epochs'] == min(val, key=lambda r: r['validation_loss'])['epoch']
            else:
                early = next(r for r in result['training'] if r['phase'] == 'early' and r['seed'] == seed)
                assert record['selected_epochs'] == early['selected_epochs'] == len(record['history'])
            checkpoint = torch.load(directory / f'{phase}_seed{seed}.pt', map_location='cpu', weights_only=False)
            assert checkpoint['fit_ids'] == phases[phase] and checkpoint['config'] == config
            assert set(checkpoint['subject_mapping']) == set(data.loc[phases[phase]].participant_id)
            assert all(torch.isfinite(v).all() for v in checkpoint['state_dict'].values())
            transformed = joblib.load(directory / f'{phase}_seed{seed}.preprocessor.joblib')
            frame = data.loc[phases[phase]]
            expected = FoldPreprocessor(schema['features']['fused'],
                [c for c in schema['log_before_standardization'] if c in schema['features']['fused']]).fit(frame)
            np.testing.assert_array_equal(transformed.transform(frame), expected.transform(frame))
            checks['checkpoints'] += 1
        outer_predictions = pd.read_csv(directory / 'outer_predictions.tsv', sep='\t')
        inner_predictions = pd.read_csv(directory / 'inner_predictions.tsv', sep='\t')
        predictions.append(outer_predictions)
        assert len(result['outer_scores']) == 12 and len(result['inner_scores']) == 36
        for phase, table, records in [('inner', inner_predictions, result['inner_scores']),
                                       ('outer', outer_predictions, result['outer_scores'])]:
            fit_frame = data.loc[phases[phase]]; x = pre[phase].transform(fit_frame)
            target = data.loc[fold['inner_validation' if phase == 'inner' else 'outer_test']['sample_ids']]
            for record in records:
                subset = table[(table.model == record['model']) & (table.arm == record['arm']) &
                               (table.ratio == record['ratio']) & (table.seed == record['seed'])]
                assert len(subset) == len(target) and set(subset.sample_id) == set(target.index)
                np.testing.assert_array_equal(subset.y_true, data.loc[subset.sample_id].class_id)
                score = (subject_mean_metrics(subset.y_true.to_numpy(), subset.y_pred.to_numpy(), subset.participant_id.to_numpy())
                         if phase == 'inner' else metrics(subset.y_true.to_numpy(), subset.y_pred.to_numpy()))
                for metric in METRICS:
                    assert abs(score[metric] - record[metric]) < 1e-12
                if phase == 'outer':
                    model = joblib.load(directory / f'classifier_{record["model"]}_ratio{int(record["ratio"]*100)}_seed{record["seed"]}.joblib')
                    np.testing.assert_array_equal(model.predict(pre[phase].transform(target)),
                        subset.set_index('sample_id').loc[target.index].y_pred)
                    checks['classifier_replays'] += 1
            arms = ['fm', 'fm_no_eye', 'fm_no_subject'] if phase == 'inner' else ['fm']
            for seed in config['seeds']:
                for ratio in config['ratios']:
                    anchors = matching_anchors(fit_frame.participant_id.to_numpy(), fit_frame.class_id.to_numpy(), ratio, seed)
                    for arm in arms:
                        saved = np.load(directory / 'generation' / f'{phase}_{arm}_ratio{int(ratio*100)}_seed{seed}.npz')
                        np.testing.assert_array_equal(saved['anchor_ids'], np.asarray(fit_frame.index[anchors], str))
                        np.testing.assert_array_equal(saved['y_generated'], fit_frame.class_id.to_numpy()[anchors])
                        np.testing.assert_array_equal(saved['X_generated'][:, 153:], x[anchors, 153:])
                        assert np.isfinite(saved['X_generated']).all()
                        assert (saved['X_generated'][:, :153] >= x[:, :153].min(0) - 1e-12).all()
                        assert (saved['X_generated'][:, :153] <= x[:, :153].max(0) + 1e-12).all()
                        checks['augmentation_files'] += 1
                    if phase == 'outer' and ratio == .25:
                        checkpoint = torch.load(directory / f'outer_seed{seed}.pt', weights_only=False, map_location='cpu')
                        model = FeatureFlow(len(checkpoint['subject_mapping']), config)
                        model.load_state_dict(checkpoint['state_dict']); model.eval()
                        replay, _ = generate(model, checkpoint['subject_mapping'], x, fit_frame.class_id.to_numpy(),
                            fit_frame.participant_id.to_numpy(), anchors, seed + 100000,
                            (x[:, :153].min(0), x[:, :153].max(0)), config['sampling']['steps'])
                        np.testing.assert_array_equal(replay, saved['X_generated'])
                        checks['generation_replays'] += 1
                        if fid == splits['folds'][0]['fold_id'] and seed == 11:
                            params = json.loads((base / 'inner_selection_frozen.json').read_text())['classifier_params']
                            for name in classic['models']:
                                fitted = classifier(name, params[f'fused/{name}'], classic).fit(
                                    np.r_[x, replay], np.r_[fit_frame.class_id.to_numpy(), saved['y_generated']])
                                stored = joblib.load(directory / f'classifier_{name}_ratio25_seed11.joblib')
                                np.testing.assert_array_equal(fitted.predict(pre['outer'].transform(target)),
                                                              stored.predict(pre['outer'].transform(target)))
                                checks['independent_refits'] += 1
        inner = pd.DataFrame(result['inner_scores'])
        for choice in result['ratio_selection']:
            subset = inner[(inner.model == choice['model']) & (inner.arm == 'fm')]
            ranked = subset.groupby('ratio')[['balanced_accuracy', 'macro_f1']].mean().reset_index().sort_values(
                ['balanced_accuracy', 'macro_f1', 'ratio'], ascending=[False, False, True])
            assert float(ranked.iloc[0].ratio) == choice['selected_ratio']
        for seed in config['seeds']:
            diagnostic = np.load(directory / 'generation' / f'validation_diagnostic_seed{seed}.npz')
            assert set(diagnostic['condition_ids']) == set(fold['inner_validation']['sample_ids'])
            assert str(diagnostic['role']) == 'diagnostic_only_not_augmentation'
            tstr = np.load(directory / 'generation' / f'tstr_seed{seed}.npz')
            np.testing.assert_array_equal(tstr['anchor_ids'], np.asarray(phases['inner'], str))
            checks['diagnostic_files'] += 2
    combined = pd.concat(predictions, ignore_index=True)
    expected_ids = set().union(*(set(f['outer_test']['sample_ids']) for f in splits['folds'])) if partial else set(data.index)
    for _, group in combined.groupby(['model', 'ratio', 'seed']):
        assert len(group) == len(expected_ids) and set(group.sample_id) == expected_ids
        assert not group.sample_id.duplicated().any()
    checks.update({'status': 'PARTIAL_PASS' if partial else 'PASS', 'prediction_rows': len(combined), 'folds': len(results)})
    return checks, combined


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    REPORT.mkdir(exist_ok=True, parents=True)
    classic, schema, splits, data = load_inputs(); config = json.loads(CONFIG.read_text())
    results = [json.loads((RUN / f['fold_id'] / 'results.json').read_text()) for f in splits['folds']]
    with threadpool_limits(limits=1):
        checks, predictions = validate(config, classic, schema, splits, data, results)
    write_json(REPORT / 'validation.json', checks); save(predictions, 'outer_predictions.tsv')
    selected = []; fixed = []; diagnostics_rows = []; ablation = []; tstr = []; epochs = []; gate = []; identities = []
    for result in results:
        fid = result['fold_id']; old = json.loads((ROOT / 'artifacts/stages_6_7_v1' / fid / 'results.json').read_text())
        inner_fit_ids = next(r['fit_ids'] for r in result['training'] if r['phase'] == 'inner')
        inner_pre = joblib.load(ROOT / 'artifacts/stages_6_7_v1' / fid / 'fused_preprocessors.joblib')['inner']
        identities.append({'fold_id': fid, 'seed': 0, 'kind': 'real_inner',
            **ratio_identity_audit(data.loc[inner_fit_ids, schema['features']['fused']].to_numpy(float), schema['features']['fused'])})
        for seed in config['seeds']:
            generated = np.load(RUN / fid / 'generation' / f'tstr_seed{seed}.npz')['X_generated']
            identities.append({'fold_id': fid, 'seed': seed, 'kind': 'synthetic_inner',
                **ratio_identity_audit(inner_pre.inverse_transform(generated), schema['features']['fused'])})
        flow = pd.DataFrame(result['outer_scores']); old_aug = pd.DataFrame(old['augmentation'])
        for record in result['outer_scores']: fixed.append({'fold_id': fid, **record})
        for record in result['diagnostics']: diagnostics_rows.append({'fold_id': fid, **record})
        for record in result['inner_scores']: ablation.append({'fold_id': fid, **record})
        for record in result['tstr']: tstr.append({'fold_id': fid, **record})
        for record in result['training']:
            if record['phase'] == 'early':
                epochs.append({'fold_id': fid, 'seed': record['seed'], 'selected_epochs': record['selected_epochs'],
                               'epochs_run': len(record['history']), 'parameter_count': record['parameter_count']})
        for choice in result['ratio_selection']:
            name, ratio = choice['model'], choice['selected_ratio']
            for arm in ['fm', 'duplicate', 'gaussian_class_subject', 'gaussian_class_subject_eye']:
                table = flow if arm == 'fm' else old_aug
                subset = table[(table.model == name) & (table.arm == arm) & (table.ratio == ratio)]
                assert len(subset) == 3
                selected.append({'fold_id': fid, 'model': name, 'arm': arm, 'ratio': ratio,
                                 **{m: float(subset[m].mean()) for m in METRICS}})
            baseline = next(r for r in old['baseline'] if r['model'] == name and r['modality'] == 'fused')
            selected.append({'fold_id': fid, 'model': name, 'arm': 'real', 'ratio': 0., **{m: baseline[m] for m in METRICS}})
            old_inner = pd.DataFrame(old['inner_augmentation_scores']); new_inner = pd.DataFrame(result['inner_scores'])
            ga = {'fold_id': fid, 'model': name, 'ratio': ratio}
            for arm in ['fm', 'duplicate', 'gaussian_class_subject', 'gaussian_class_subject_eye']:
                table = new_inner if arm == 'fm' else old_inner
                ga[arm] = float(table[(table.model == name) & (table.arm == arm) & (table.ratio == ratio)].balanced_accuracy.mean())
            ga['fm_beats_both_gaussians_and_duplicate'] = ga['fm'] > max(ga[a] for a in ['duplicate', 'gaussian_class_subject', 'gaussian_class_subject_eye'])
            gate.append(ga)
    selected = pd.DataFrame(selected); save(selected, 'selected_per_subject.tsv')
    summary = summarize(selected, ['model', 'arm']); save(summary, 'selected_summary.tsv')
    fixed = pd.DataFrame(fixed).groupby(['fold_id', 'model', 'ratio'])[METRICS].mean().reset_index()
    save(fixed, 'fixed_ratio_per_subject.tsv'); save(summarize(fixed, ['model', 'ratio']), 'fixed_ratio_summary.tsv')
    diagnostics_frame = pd.DataFrame(diagnostics_rows); save(diagnostics_frame.drop(columns='c2st_auc_folds'), 'diagnostics_inner_validation.tsv')
    save(pd.DataFrame(ablation), 'condition_ablation_inner.tsv'); save(pd.DataFrame(tstr), 'tstr_inner.tsv')
    save(pd.DataFrame(epochs), 'epoch_selection.tsv'); save(pd.DataFrame(gate), 'inner_continuation_evidence.tsv')
    save(pd.DataFrame(identities), 'feature_ratio_identity_audit.tsv')
    comparisons = []
    for name in classic['models']:
        table = selected[selected.model == name].pivot(index='fold_id', columns='arm', values='balanced_accuracy')
        for arm in ['real', 'duplicate', 'gaussian_class_subject', 'gaussian_class_subject_eye']:
            delta = table.fm - table[arm]; low, high = mean_interval(delta)
            p = float(wilcoxon(delta, alternative='two-sided').pvalue) if np.any(delta) else 1.
            comparisons.append({'model': name, 'reference': arm, 'delta_percentage_points': float(delta.mean() * 100),
                'ci95_low_pp': low * 100, 'ci95_high_pp': high * 100, 'p_raw': p, 'n_subjects': 12,
                'improved_subjects': int((delta > 0).sum())})
    order = np.argsort([row['p_raw'] for row in comparisons]); last = 0
    for rank, idx in enumerate(order):
        last = max(last, min(1., (len(order) - rank) * comparisons[idx]['p_raw']))
        comparisons[idx]['p_holm'] = last
    save(pd.DataFrame(comparisons), 'paired_comparisons_exploratory.tsv')
    # Descriptive only: inner folds overlap and validation people recur.
    ablation_summary = pd.DataFrame(ablation).groupby(['model', 'arm', 'ratio'])[METRICS].mean().reset_index()
    save(ablation_summary, 'condition_ablation_inner_summary.tsv')
    tstr_summary = pd.DataFrame(tstr).groupby('model')[METRICS].mean().reset_index(); save(tstr_summary, 'tstr_inner_summary.tsv')
    diag_summary = diagnostics_frame.select_dtypes(include='number').drop(columns='seed').mean().to_dict()
    raw_auc = np.asarray([a for row in diagnostics_rows for a in row['c2st_auc_folds']])
    diag_summary['c2st_fold_auc_min'] = float(raw_auc.min())
    diag_summary['c2st_fold_auc_max'] = float(raw_auc.max())
    diag_summary['c2st_fold_auc_below_half_fraction'] = float((raw_auc < .5).mean())
    diag_summary['c2st_fold_mean_absolute_distance_from_half'] = float(np.abs(raw_auc - .5).mean())
    diag_summary['synthetic_ratio_identity_violation_fraction'] = float(np.mean([r['fraction_ratio_cells_error_over_1pct'] for r in identities if r['kind'] == 'synthetic_inner']))
    diag_summary['real_ratio_identity_violation_fraction'] = float(np.mean([r['fraction_ratio_cells_error_over_1pct'] for r in identities if r['kind'] == 'real_inner']))
    write_json(REPORT / 'diagnostics_summary.json', diag_summary)
    manifest = json.loads((RUN / 'run_manifest.json').read_text())
    figures = REPORT / 'figures'; figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    names = ['real', 'duplicate', 'gaussian_class_subject', 'gaussian_class_subject_eye', 'fm']
    labels = ['Real', 'Duplicate', 'Gaussian\nclass+person', 'Gaussian\nclass+person+eye', 'Flow matching']
    for ax, name in zip(axes, classic['models']):
        tab = summary[summary.model == name].set_index('arm').loc[names]
        values = tab.balanced_accuracy_mean.to_numpy() * 100
        error = np.vstack([values - tab.balanced_accuracy_ci95_low.to_numpy() * 100,
                           tab.balanced_accuracy_ci95_high.to_numpy() * 100 - values])
        ax.bar(np.arange(5), values, color=['#8595a1', '#bcc6cd', '#d3b48d', '#7faea2', '#426cc3'], yerr=error, capsize=3)
        ax.set_xticks(np.arange(5), labels, fontsize=8); ax.set_title('SVM-RBF' if name == 'svm_rbf' else 'Random Forest')
        for i, value in enumerate(values): ax.text(i, value + 1, f'{value:.2f}', ha='center', fontsize=9)
        ax.axhline(100/3, color='gray', linestyle='--', linewidth=1); ax.set_ylim(0, 80)
    axes[0].set_ylabel('Balanced accuracy (%)')
    fig.suptitle('12-subject LOSO | Ratio chosen on inner validation | 3 generator seeds')
    fig.tight_layout(); fig.savefig(figures / 'outer_comparison.png', dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, color in [('svm_rbf', '#426cc3'), ('random_forest', '#d18c4c')]:
        tab = selected[selected.model == name].pivot(index='fold_id', columns='arm', values='balanced_accuracy')
        ax.plot(np.arange(12), (tab.fm - tab.duplicate) * 100, 'o-', color=color, label=name)
    ax.axhline(0, color='gray'); ax.set_xticks(np.arange(12), [f.replace('loso_sub-', '') for f in tab.index])
    ax.set_xlabel('Held-out subject'); ax.set_ylabel('FM minus matched duplication (percentage points)'); ax.legend()
    fig.tight_layout(); fig.savefig(figures / 'paired_subject_differences.png', dpi=180); plt.close(fig)
    fig, axes = plt.subplots(3, 4, figsize=(12, 8))
    for ax, result in zip(axes.flat, results):
        for record in result['training']:
            if record['phase'] != 'early': continue
            history = [r for r in record['history'] if 'validation_loss' in r]
            ax.plot([r['epoch'] for r in history], [r['validation_loss'] for r in history],
                    label=f'seed {record["seed"]}', linewidth=1)
            best = next(r for r in history if r['epoch'] == record['selected_epochs'])
            ax.scatter([best['epoch']], [best['validation_loss']], s=14)
        ax.set_title(result['fold_id'], fontsize=9); ax.set_yscale('log'); ax.tick_params(labelsize=7)
        ax.set_xlabel('Epoch', fontsize=8); ax.set_ylabel('Validation flow MSE', fontsize=8)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle('Fixed-noise EMA validation loss | Dots mark selected epochs | Separate y-scales')
    fig.tight_layout(); fig.savefig(figures / 'generator_validation_curves.png', dpi=160); plt.close(fig)
    lines = ['گزارش مراحل ۸، ۹ و ۱۰', '', 'مرحله ۸: ResMLP با سه بلوک FiLM، عرض ۱۲۸ و Flow Matching؛ تولید ۱۵۳ ویژگی EEG با شرط ۲۲ ویژگی چشم، کلاس و فرد.',
             'سه seed برابر 11، 22، 33؛ Euler با ۳۲ گام؛ EMA=0.999؛ حذف تصادفی مستقل ۱۰٪ شرط‌ها در آموزش.',
             f'تعداد پارامترها: {epochs[0]["parameter_count"]:,}. انتخاب epoch فقط روی تقسیم داخلی از پیش ثبت‌شده.',
             f'بازه epoch انتخاب‌شده: {min(r["selected_epochs"] for r in epochs)} تا {max(r["selected_epochs"] for r in epochs)}.',
             f'در {sum(r["selected_epochs"] == config["training"]["max_epochs"] for r in epochs)} مورد از ۳۶ آموزش انتخاب epoch، بهترین مقدار در سقف ۳۰۰ epoch بود؛ همگرایی کامل تضمین نشده است.',
             'پس از انتخاب epoch، آموزش از ابتدا روی inner_train و سپس outer_train انجام شده است.', '',
             'مرحله ۹: همان ۱۲ دور LOSO، همان تنظیمات طبقه‌بند و همان anchorهای مرحله ۷؛ نسبت ۲۵٪ یا ۵۰٪ فقط با validation داخلی انتخاب شده است.',
             'در جدول زیر همه کنترل‌ها در نسبت انتخاب‌شده FM سنجیده شده‌اند؛ Gaussian با نسبت انتخابی مستقل در گزارش مرحله ۷ آمده است.',
             'سه seed ابتدا در هر فرد میانگین می‌شوند؛ سپس ۱۲ فرد وزن برابر دارند.']
    for row in summary.to_dict('records'):
        lines.append(f'{row["model"]} | {row["arm"]}: BA={row["balanced_accuracy_mean"]*100:.2f}% | Accuracy={row["accuracy_mean"]*100:.2f}% | Macro-F1={row["macro_f1_mean"]*100:.2f}%')
    lines += ['', 'مقایسه اکتشافی FM با کنترل‌ها؛ CI با bootstrap افراد، p با Wilcoxon جفتی و اصلاح Holm برای ۸ مقایسه:']
    for row in comparisons:
        lines.append(f'{row["model"]} vs {row["reference"]}: delta={row["delta_percentage_points"]:+.2f} pp; CI95=[{row["ci95_low_pp"]:.2f},{row["ci95_high_pp"]:.2f}]; p_Holm={row["p_holm"]:.4f}')
    lines += ['', 'مرحله ۱۰: همه تشخیص‌ها روی validation داخلی؛ برای فرد دیده‌نشده از شناسه null استفاده شده است.',
              f'C2ST AUC میانگین: {diag_summary["c2st_auc_subject_held_out"]:.3f}؛ بازه AUC دورهای داخلی: [{raw_auc.min():.3f},{raw_auc.max():.3f}].',
              f'در {100*(raw_auc < .5).mean():.1f}٪ آزمون‌ها AUC کمتر از ۰٫۵ است؛ میانگین فاصله مطلق از ۰٫۵ برابر {np.abs(raw_auc-.5).mean():.3f} است.',
              'AUC کمتر از ۰٫۵ می‌تواند نشان‌دهنده معکوس‌شدن جهت امتیاز بین افراد باشد؛ میانگین نزدیک ۰٫۵ با جهت‌های مخالف، اثبات شباهت واقعی و مصنوعی نیست.',
              f'MMD² مشترک EEG+چشم: {diag_summary["mmd2_joint"]:.5f}؛ با چشم جابه‌جا: {diag_summary["mmd2_joint_shuffled_eye"]:.5f}.',
              f'Flow loss فرد دیده‌شده: {diag_summary["seen_subject_flow_loss"]:.5f}؛ با چشم جابه‌جا: {diag_summary["seen_subject_shuffled_flow_loss"]:.5f}.',
              f'MSE پیش‌بینی چشم از EEG واقعی: {diag_summary["eye_regression_real_mse"]:.4f}؛ مصنوعی: {diag_summary["eye_regression_synthetic_mse"]:.4f}؛ چشم جابه‌جا: {diag_summary["eye_regression_shuffled_mse"]:.4f}.',
              f'نسبت فاصله نزدیک‌ترین همسایه مصنوعی به واقعی برای افراد validation: {diag_summary["nn_synthetic_real_ratio"]:.3f}.',
              f'کپی بسیار نزدیک از آموزش با شرط anchor آموزشی: {diag_summary["training_anchor_near_copy_fraction"]*100:.3f}%. این آزمون به تنهایی حفظ‌نکردن داده را اثبات نمی‌کند.',
              'حذف شرط چشم و فرد، مداخله هنگام نمونه‌گیری از همان مدل dropout است؛ معادل آموزش مدل مستقل بدون آن شرط نیست.',
              f'بررسی توصیفی نسبت‌های طیفی طبق کد رسمی: خطای رابطه بیش از ۱٪ در {100*diag_summary["real_ratio_identity_violation_fraction"]:.2f}٪ نسبت‌های واقعی و {100*diag_summary["synthetic_ratio_identity_violation_fraction"]:.2f}٪ نسبت‌های مصنوعی. این بررسی تنظیمات یا خروجی مولد را تغییر نداده است.',
              'نتایج TSTR و حذف شرط‌ها در فایل‌های جدا ثبت شده‌اند؛ validationهای داخلی هم‌پوشانی دارند و آمار آن‌ها توصیفی است.', '',
              f'زمان اجرای مدل‌ها: {manifest["seconds"]/60:.2f} دقیقه، CPU، سه worker. نصب، پیاده‌سازی و بررسی گزارش جدا هستند.',
              f'کنترل صحت: PASS؛ {checks["checkpoints"]} checkpoint، {checks["augmentation_files"]} فایل افزایش داده، {checks["classifier_replays"]} بازپخش طبقه‌بند و {checks["generation_replays"]} بازپخش مولد.',
              'محدودیت‌ها: ویژگی تولید می‌شود نه EEG خام؛ هویت‌های جبری ویژگی‌های مشتق تضمین نشده‌اند؛ clipping از بازه آموزش است.',
              'کلاس نخست tutorial/تمرین است، نه استراحت. کالیبراسیون بدون برچسب هر فرد و پیش‌پردازش آفلاین حفظ شده‌اند.',
              'نتایج pipeline اصلاح‌شده‌اند و بازتولید عددی دقیق مقاله نیستند. آموزش‌های LOSO هم‌پوشان‌اند؛ استنباط آماری اکتشافی است.',
              'هیچ معماری یا تنظیمی بر اساس نتیجه آزمون بیرونی تغییر نکرده است. MiniG8 و DDPM اجرا نشده‌اند.']
    (REPORT / 'completion_report_fa.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write_json(REPORT / 'results_summary.json', {'status': 'complete', 'validation': checks,
        'summary': summary.to_dict('records'), 'comparisons': comparisons, 'diagnostics': diag_summary,
        'execution_seconds': manifest['seconds']})
    write_json(REPORT / 'report_sha256.json', {p.relative_to(REPORT).as_posix(): sha256(p)
        for p in REPORT.rglob('*') if p.is_file() and p.name != 'report_sha256.json'})
    print(json.dumps({'validation': checks, 'summary': summary[['model', 'arm', 'balanced_accuracy_mean']].to_dict('records')}, indent=2))


if __name__ == '__main__':
    main()
