"""Create the final Persian report from independently validated completed runs.

This script performs no training, model selection or changes to frozen inputs.
"""
from pathlib import Path
import json
import sys
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'artifacts/feature_transformer_v1_transformer'
REPORT = ROOT / 'reports/feature_transformer_v1_transformer'
sys.path.insert(0, str(ROOT / 'scripts'))
from summarize_feature_transformer import interval


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    validation = json.loads((REPORT / 'validation.json').read_text())
    manifest = json.loads((RUN / 'run_manifest.json').read_text())
    assert validation['status'] == 'PASS' and validation['folds'] == 12
    assert manifest['status'] == 'complete' and len(manifest['completed_folds']) == 12
    summary = pd.read_csv(REPORT / 'summary.tsv', sep='\t')
    people = pd.read_csv(REPORT / 'selected_per_subject.tsv', sep='\t')
    comparisons = pd.read_csv(REPORT / 'exploratory_paired_comparisons.tsv', sep='\t')
    previous = pd.read_csv(ROOT / 'reports/stages_8_10/selected_per_subject.tsv', sep='\t')
    diagnostics = pd.read_csv(REPORT / 'diagnostics.tsv', sep='\t')
    ablations = pd.read_csv(REPORT / 'inner_condition_ablations.tsv', sep='\t')
    training = pd.read_csv(REPORT / 'training.tsv', sep='\t')
    tstr = pd.read_csv(REPORT / 'tstr.tsv', sep='\t')
    metrics = ['accuracy', 'balanced_accuracy', 'macro_f1']
    arms = ['real', 'duplicate', 'gaussian_class_subject', 'gaussian_class_subject_eye', 'transformer']
    friendly = {'real': 'فقط واقعی', 'duplicate': 'تکرار واقعی',
                'gaussian_class_subject': 'Gaussian: کلاس و فرد',
                'gaussian_class_subject_eye': 'Gaussian: کلاس، فرد و چشم',
                'fm_previous': 'ResMLP–FM قبلی', 'transformer': 'Transformer–FM جدید'}
    combined = []
    for model in ['svm_rbf', 'random_forest']:
        for arm in arms:
            row = summary[(summary.model == model) & (summary.arm == arm)].iloc[0]
            combined.append({'model': model, 'arm': arm, **{m: float(row[m]) for m in metrics}})
        rows = previous[(previous.model == model) & (previous.arm == 'fm')]
        assert rows.fold_id.nunique() == 12
        combined.append({'model': model, 'arm': 'fm_previous', **{m: float(rows[m].mean()) for m in metrics}})
    pd.DataFrame(combined).to_csv(REPORT / 'comparison_with_previous.tsv', sep='\t', index=False)

    previous_comparisons = []
    for model in ['svm_rbf', 'random_forest']:
        new = people[(people.model == model) & (people.arm == 'transformer')].set_index('fold_id')
        old = previous[(previous.model == model) & (previous.arm == 'fm')].set_index('fold_id').loc[new.index]
        delta = new.balanced_accuracy - old.balanced_accuracy
        lo, hi = interval(delta)
        previous_comparisons.append({'model': model, 'control': 'previous_resmlp', 'delta_ba': float(delta.mean()),
            'ci_low': lo, 'ci_high': hi, 'p': float(wilcoxon(delta).pvalue) if np.any(delta) else 1.,
            'subjects_improved': int((delta > 1e-12).sum()), 'subjects_worse': int((delta < -1e-12).sum())})
    order = np.argsort([r['p'] for r in previous_comparisons]); running = 0.
    for rank, i in enumerate(order):
        running = max(running, min(1., previous_comparisons[i]['p'] * (2-rank)))
        previous_comparisons[i]['p_holm_two_historical_comparisons'] = running
    pd.DataFrame(previous_comparisons).to_csv(REPORT / 'paired_previous_model_exploratory.tsv', sep='\t', index=False)

    original_results = [json.loads(p.read_text()) for p in sorted(RUN.glob('loso_*/results.json'))]
    aucs = [a for result in original_results for row in result['diagnostics'] for a in row['c2st_auc_folds']]
    audit_rows = [a for result in original_results for a in result['generation_audit']]
    selections = [{'fold_id': result['fold_id'], 'model': choice['model'], 'ratio': choice['selected_ratio']}
                  for result in original_results for choice in result['ratio_selection']]
    pd.DataFrame(selections).to_csv(REPORT / 'selected_ratios.tsv', sep='\t', index=False)
    class_rows = []
    for result in original_results:
        table = pd.read_csv(RUN / result['fold_id'] / 'outer_predictions.tsv', sep='\t')
        for choice in result['ratio_selection']:
            for arm in ['real', 'transformer']:
                part = table[(table.model == choice['model']) & (table.arm == arm)]
                if arm != 'real': part = part[part.ratio == choice['selected_ratio']]
                for (seed, target), group in part.groupby(['seed', 'y_true']):
                    class_rows.append({'fold_id':result['fold_id'], 'model':choice['model'], 'arm':arm,
                        'seed':int(seed), 'class_id':int(target), 'recall':float((group.y_pred == target).mean())})
    class_recall = pd.DataFrame(class_rows).groupby(['fold_id','model','arm','class_id']).recall.mean().reset_index()
    class_recall = class_recall.groupby(['model','arm','class_id']).recall.mean().reset_index()
    class_recall['class_label'] = class_recall.class_id.map({0:'tutorial',1:'low',2:'high'})
    class_recall.to_csv(REPORT / 'per_class_recall.tsv', sep='\t', index=False)
    for row in combined:
        if row['arm'] in ['real','transformer']:
            values = class_recall[(class_recall.model == row['model']) & (class_recall.arm == row['arm'])].recall
            assert abs(values.mean() - row['balanced_accuracy']) < 1e-10
    ablation_summary = ablations.groupby(['model', 'arm', 'ratio'])[metrics].mean().reset_index()
    ablation_summary.to_csv(REPORT / 'condition_ablation_inner_summary.tsv', sep='\t', index=False)
    tstr.groupby('model')[metrics].mean().to_csv(REPORT / 'tstr_inner_summary.tsv', sep='\t')
    diag_summary = {k: float(diagnostics[k].mean()) for k in [
        'mmd2_eeg', 'mmd2_joint', 'mmd2_joint_shuffled_eye', 'seen_flow_loss', 'seen_shuffled_flow_loss',
        'eye_regression_real_mse', 'eye_regression_synthetic_mse', 'eye_regression_shuffled_mse',
        'c2st_auc_subject_held_out', 'c2st_mean_abs_distance_from_half',
        'training_anchor_nn_median', 'training_leave_one_out_nn_median', 'training_anchor_near_copy_fraction']}
    diag_summary.update(c2st_auc_min=float(min(aucs)), c2st_auc_max=float(max(aucs)),
        c2st_auc_fraction_below_half=float(np.mean(np.array(aucs) < .5)),
        generated_ratio_cells_checked=sum(row['ratio_cells'] for row in audit_rows),
        generated_ratio_max_relative_error=max(row['ratio_max_relative_error'] for row in audit_rows),
        generated_ratio_fraction_over_1pct=max(row['ratio_fraction_over_1pct'] for row in audit_rows))
    epochs = training[training.phase == 'early'].selected_epochs
    runtime = {'sum_recorded_completed_fold_hours': sum(r['summary']['seconds'] for r in original_results) / 3600,
               'selected_epochs_min': int(epochs.min()), 'selected_epochs_max': int(epochs.max()),
               'selected_epochs_median': float(epochs.median()),
               'selected_epochs_at_maximum': int((epochs == manifest['config']['training']['max_epochs']).sum()),
               'excludes': 'Only durations stored in completed fold records are summed; not end-to-end wall time.'}
    bundle = {'status': 'complete', 'subjects': 12, 'windows': 704, 'seeds': manifest['config']['seeds'],
              'comparison': combined, 'paired_controls': comparisons.to_dict('records'),
              'paired_previous': previous_comparisons, 'diagnostics': diag_summary,
              'training': runtime, 'validation': validation,
              'limitations': ['Historical ResMLP comparison also changes EMA, feature-ratio constraints and software runtime; not an isolated architecture ablation.',
                              'New Gaussian/duplicate controls use the ratio selected by the new Transformer.',
                              'Same cohort examined previously; comparisons exploratory.',
                              'Inference-only condition dropout ablations; overlapping inner validation subjects.',
                              'Per-person unlabeled calibration and offline preprocessing inherited.']}
    (REPORT / 'final_results.json').write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding='utf-8')
    text = ['گزارش نهایی Transformer–Flow Matching', '',
        'هر ۱۲ دور LOSO و سه seed در رکوردهای این اجرا کامل است.',
        'SVM-RBF و Random Forest، کنترل‌های تکرار و Gaussian، تشخیص کیفیت و گزارش آماری کامل‌اند.',
        '۷۰۴ پنجره؛ ۱۵۳ ویژگی EEG و ۲۲ ویژگی چشم. ۱۳۸ ستون EEG تولید و ۱۵ نسبت طیفی بازسازی می‌شود.',
        'سه seed ابتدا در هر فرد میانگین می‌شوند؛ سپس ۱۲ فرد وزن برابر دارند. نسبت ۲۵٪ یا ۵۰٪ فقط با validation داخلی انتخاب شده است.', '',
        'تمام مقادیر جدول زیر درصد هستند:']
    for model in ['svm_rbf', 'random_forest']:
        text += ['', 'SVM-RBF' if model == 'svm_rbf' else 'Random Forest']
        for arm in ['real', 'duplicate', 'gaussian_class_subject', 'gaussian_class_subject_eye', 'fm_previous', 'transformer']:
            row = next(r for r in combined if r['model'] == model and r['arm'] == arm)
            text.append(f"{friendly[arm]} | Accuracy={row['accuracy']*100:.2f} | Balanced Accuracy={row['balanced_accuracy']*100:.2f} | Macro-F1={row['macro_f1']*100:.2f}")
    text += ['', 'تفاوت Balanced Accuracy مدل جدید با کنترل‌ها؛ واحد درصد، CI با bootstrap افراد، Wilcoxon جفتی و اصلاح Holm:']
    for row in comparisons.to_dict('records'):
        text.append(f"{row['model']} vs {row['control']}: delta={row['delta_ba']*100:+.2f}; CI95=[{row['ci_low']*100:.2f},{row['ci_high']*100:.2f}]; p_Holm={row['p_holm']:.4f}")
    positive = comparisons[(comparisons.delta_ba > 0) & (comparisons.ci_low > 0) & (comparisons.p_holm < .05)]
    if len(positive) == 0:
        text += ['در مقایسه‌های بالا هیچ بهبود مثبتِ پشتیبانی‌شده هم‌زمان با CI و آزمون اصلاح‌شده مشاهده نشد؛ افزایش عملکرد این مولد روی دادهٔ فعلی تأیید نشده است.']
    text += ['', 'مقایسهٔ اکتشافی با مدل سبک قبلی؛ علاوه بر معماری، EMA و بازسازی نسبت‌ها و نسخهٔ محیط هم متفاوت‌اند:']
    for row in previous_comparisons:
        text.append(f"{row['model']}: delta={row['delta_ba']*100:+.2f}; CI95=[{row['ci_low']*100:.2f},{row['ci_high']*100:.2f}]; بهتر در {row['subjects_improved']}/12 فرد")
    text += ['', 'کیفیت تولید و شرط چشم:',
        f"روابط ۱۵ نسبت طیفی: {diag_summary['generated_ratio_cells_checked']} مقدار بررسی شد؛ بیشترین خطای نسبی {diag_summary['generated_ratio_max_relative_error']:.3g}؛ سهم خطای بیش از ۱٪ برابر {diag_summary['generated_ratio_fraction_over_1pct']:.2%}. این فقط سازگاری همین روابط است، نه اعتبار فیزیولوژیک همهٔ ویژگی‌ها.",
        f"MMD² مشترک با چشم واقعی: {diag_summary['mmd2_joint']:.5f}؛ با چشم جابه‌جا: {diag_summary['mmd2_joint_shuffled_eye']:.5f}.",
        f"Flow loss با چشم واقعی: {diag_summary['seen_flow_loss']:.5f}؛ با چشم جابه‌جا: {diag_summary['seen_shuffled_flow_loss']:.5f}.",
        f"C2ST AUC میانگین: {diag_summary['c2st_auc_subject_held_out']:.3f}؛ بازه [{min(aucs):.3f}, {max(aucs):.3f}]؛ میانگین فاصلهٔ مطلق از ۰٫۵: {diag_summary['c2st_mean_abs_distance_from_half']:.3f}. میانگین AUC به‌تنهایی نشانهٔ واقع‌گرایی نیست.",
        f"کپی بسیار نزدیک از نمونه‌های آموزشی در آزمون نزدیک‌ترین همسایه: {diag_summary['training_anchor_near_copy_fraction']:.2%}. این آزمون به‌تنهایی حفظ‌نکردن داده را ثابت نمی‌کند.",
        'حذف شرط‌ها، مداخله هنگام نمونه‌گیری از همان مدل است؛ معادل آموزش مستقل بدون شرط نیست. تشخیص‌ها روی validation داخلی‌اند و این افراد بین foldها هم‌پوشانی دارند.',
        '', f"epoch انتخاب‌شده: {runtime['selected_epochs_min']} تا {runtime['selected_epochs_max']}؛ میانه {runtime['selected_epochs_median']:.1f}.",
        f"جمع زمان ثبت‌شدهٔ foldهای کامل: {runtime['sum_recorded_completed_fold_hours']:.2f} ساعت؛ این عدد زمان کل دیواری نیست.",
        f"کنترل صحت: {validation['status']}؛ {validation['checkpoints']} checkpoint، {validation['augmentation_files']} فایل افزایش داده، {validation['classifier_replays']} بازپخش طبقه‌بند و {validation['generation_replays']} بازپخش مولد.",
        'کالیبراسیون بدون برچسب هر فرد و پیش‌پردازش آفلاین حفظ شده‌اند. کل این مقایسه، روی مجموعه‌ای که قبلاً بررسی شده، اکتشافی است.']
    (REPORT / 'completion_report_fa.txt').write_text('\n'.join(text) + '\n', encoding='utf-8')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    plot_arms = ['real', 'duplicate', 'fm_previous', 'transformer']
    labels = ['Real only', 'Duplication', 'Previous\nResMLP-FM', 'New\nTransformer-FM']
    colors = ['#8794a1', '#acb9c5', '#a59bc8', '#287e95']
    for ax, model in zip(axes, ['svm_rbf', 'random_forest']):
        means = []; lower = []; upper = []
        for arm in plot_arms:
            vals = (previous[(previous.model == model) & (previous.arm == 'fm')].balanced_accuracy.to_numpy()
                    if arm == 'fm_previous' else people[(people.model == model) & (people.arm == arm)].balanced_accuracy.to_numpy())
            mean = float(vals.mean()); lo, hi = interval(vals)
            means.append(mean*100); lower.append((mean-lo)*100); upper.append((hi-mean)*100)
        for i, (mean, low, high, color) in enumerate(zip(means, lower, upper, colors)):
            ax.errorbar(i, mean, yerr=[[low], [high]], fmt='o', markersize=8, capsize=4, color=color)
        ax.set_xticks(np.arange(4), labels); ax.set_title('SVM-RBF' if model == 'svm_rbf' else 'Random Forest')
        ax.set_ylim(25, 70); ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
        ax.set_xlim(-.5, 3.6)
        for i, value in enumerate(means): ax.text(i+.1, value, f'{value:.2f}', ha='left', va='center', fontsize=9)
    axes[0].set_ylabel('Balanced accuracy (%)')
    fig.suptitle('12-subject LOSO: mean across seeds, then equal weight per subject')
    fig.text(.5, .01, 'Error bars: subject bootstrap 95% CI. Previous model comparison is exploratory; EMA/constraints also changed.', ha='center', fontsize=8)
    fig.tight_layout(rect=[0,.06,1,.94]); fig.savefig(REPORT / 'comparison_balanced_accuracy.png', dpi=170); plt.close(fig)
    hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in REPORT.iterdir() if p.is_file() and p.name != 'report_sha256.json'}
    (REPORT / 'report_sha256.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
    print(json.dumps(bundle, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
