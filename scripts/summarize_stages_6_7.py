"""Independently validate predictions/augmentation provenance and report stages 6-7."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from classic_experiments import metrics,classifier,matching_anchors
from prepare_reference_pipeline import sha256,write_json
from run_stages_6_7 import RUN,REPORT,load_inputs

METRICS=['accuracy','balanced_accuracy','macro_f1']


def save(frame,name):
    frame.to_csv(REPORT/name,sep='\t',index=False,float_format='%.12g',lineterminator='\n')


def mean_interval(values,repetitions=10000):
    values=np.asarray(values,float)
    rng=np.random.default_rng(20261208)
    draws=values[rng.integers(0,len(values),size=(repetitions,len(values)))].mean(axis=1)
    return float(np.percentile(draws,2.5)),float(np.percentile(draws,97.5))


def summarize(frame,keys):
    rows=[]
    for key,group in frame.groupby(keys,sort=True,dropna=False):
        if not isinstance(key,tuple): key=(key,)
        row=dict(zip(keys,key));row['n_subjects']=len(group)
        for metric in METRICS:
            values=group[metric].to_numpy()
            low,high=mean_interval(values)
            row.update({metric+'_mean':float(np.mean(values)),metric+'_sd':float(np.std(values,ddof=1)),
                        metric+'_ci95_low':low,metric+'_ci95_high':high})
        rows.append(row)
    return pd.DataFrame(rows)


def validate_outputs(config,schema,splits,data,results,predictions):
    manifest=json.loads((RUN/'run_manifest.json').read_text())
    assert manifest['status']=='complete' and not manifest['failed_folds']
    assert len(manifest['completed_folds'])==12
    for name,digest in manifest['input_and_implementation_sha256'].items():
        assert sha256(ROOT/name)==digest, f'Changed frozen input or implementation: {name}'
    all_ids=set(data.index)
    for _,group in predictions.groupby(['model','modality','arm','ratio','seed']):
        assert set(group.sample_id)==all_ids and not group.sample_id.duplicated().any()
    expected=data.loc[predictions.sample_id]
    np.testing.assert_array_equal(predictions.y_true.to_numpy(int),expected.class_id.to_numpy(int))
    np.testing.assert_array_equal(predictions.participant_id.to_numpy(),expected.participant_id.to_numpy())
    generated_files=0;baseline_models=0
    for fold,result in zip(splits['folds'],results):
        directory=RUN/fold['fold_id'];outer=data.loc[fold['outer_train']['sample_ids']]
        inner_ids=set(fold['inner_train']['sample_ids']);outer_ids=set(outer.index)
        test_ids=set(fold['outer_test']['sample_ids'])
        for fit in result['fit_audit']:
            assert set(fit['fit_ids'])==(inner_ids if fit['phase']=='inner' else outer_ids)
            assert not set(fit['fit_ids'])&test_ids
        local=predictions[predictions.fold_id==fold['fold_id']]
        assert sha256(directory/'test_predictions.tsv')==result['predictions_sha256']
        for record in result['baseline']+result['augmentation']:
            subset=local[(local.model==record['model'])&(local.modality==record['modality'])&
                         (local.arm==record['arm'])&(local.ratio==record['ratio'])&(local.seed==record['seed'])]
            assert set(subset.sample_id)==test_ids and len(subset)==len(test_ids)
            measured=metrics(subset.y_true.to_numpy(),subset.y_pred.to_numpy())
            for metric in METRICS: assert abs(measured[metric]-record[metric])<1e-12
        for record in result['baseline']:
            model=joblib.load(directory/f'baseline_{record["modality"]}_{record["model"]}.joblib')
            assert set(model['fit_sample_ids'])==outer_ids
            test=data.loc[fold['outer_test']['sample_ids']]
            reproduced=model['classifier'].predict(model['preprocessor'].transform(test))
            original=local[(local.arm=='real')&(local.model==record['model'])&(local.modality==record['modality'])].set_index('sample_id')
            np.testing.assert_array_equal(reproduced,original.loc[test.sample_id,'y_pred'].to_numpy())
            baseline_models+=1
        audits=result['augmentation_audit']
        for phase in ['inner','outer']:
            phase_frame=data.loc[fold['inner_train' if phase=='inner' else 'outer_train']['sample_ids']]
            for ratio in config['augmentation_ratios']:
                for seed in config['augmentation_seeds']:
                    group=[a for a in audits if a['phase']==phase and a['ratio']==ratio and a['seed']==seed]
                    assert len(group)==len(config['augmentation_arms'])
                    assert all(a['anchor_ids']==group[0]['anchor_ids'] for a in group)
                    anchors=matching_anchors(phase_frame.participant_id.to_numpy(),phase_frame.class_id.to_numpy(),ratio,seed)
                    assert group[0]['anchor_ids']==phase_frame.iloc[anchors].sample_id.tolist()
                    assert not set(group[0]['anchor_ids'])&test_ids
        scores=pd.DataFrame(result['inner_augmentation_scores'])
        for selection in result['ratio_selections']:
            sub=scores[(scores.model==selection['model'])&(scores.arm==selection['arm'])]
            ranking=sub.groupby('ratio')[['balanced_accuracy','macro_f1']].mean().reset_index().sort_values(
                ['balanced_accuracy','macro_f1','ratio'],ascending=[False,False,True])
            assert float(ranking.iloc[0].ratio)==selection['selected_ratio']
        pre=joblib.load(directory/'fused_preprocessors.joblib')['outer']
        x=pre.transform(outer);positions={name:i for i,name in enumerate(outer.index)}
        for path in sorted((directory/'augmentation').glob('*.npz')):
            with np.load(path,allow_pickle=False) as saved:
                anchor_ids=saved['anchor_ids'].tolist();indices=np.asarray([positions[name] for name in anchor_ids])
                assert set(anchor_ids).issubset(outer_ids)
                np.testing.assert_array_equal(saved['y_generated'],outer.class_id.to_numpy()[indices])
                np.testing.assert_array_equal(saved['condition_subjects'],outer.participant_id.to_numpy()[indices])
                assert saved['feature_columns'].tolist()==schema['features']['fused']
                generated=saved['X_generated']
                assert generated.shape==(len(indices),175) and np.isfinite(generated).all()
                np.testing.assert_array_equal(generated[:,153:],x[indices,153:])
                assert (generated[:,:153]>=x[:,:153].min(axis=0)-1e-12).all()
                assert (generated[:,:153]<=x[:,:153].max(axis=0)+1e-12).all()
                if path.name.startswith('duplicate_'): np.testing.assert_array_equal(generated,x[indices])
            generated_files+=1
    # Refit one saved Gaussian augmentation for each classifier as an end-to-end
    # check that saved synthetic rows reproduce the scored model predictions.
    fold=splits['folds'][0];directory=RUN/fold['fold_id']
    outer=data.loc[fold['outer_train']['sample_ids']];test=data.loc[fold['outer_test']['sample_ids']]
    pre=joblib.load(directory/'fused_preprocessors.joblib')['outer'];x=pre.transform(outer);xt=pre.transform(test)
    with np.load(directory/'augmentation/gaussian_class_subject_eye_ratio25_seed11.npz',allow_pickle=False) as saved:
        xa=np.concatenate([x,saved['X_generated']]);ya=np.concatenate([outer.class_id.to_numpy(),saved['y_generated']])
    for model in config['models']:
        record=next(r for r in results[0]['augmentation'] if r['model']==model and r['arm']=='gaussian_class_subject_eye' and r['ratio']==.25 and r['seed']==11)
        reproduced=classifier(model,record['params'],config).fit(xa,ya).predict(xt)
        original=predictions[(predictions.fold_id==fold['fold_id'])&(predictions.model==model)&
                            (predictions.arm=='gaussian_class_subject_eye')&(predictions.ratio==.25)&(predictions.seed==11)].set_index('sample_id')
        np.testing.assert_array_equal(reproduced,original.loc[test.sample_id,'y_pred'])
    return {'status':'PASS','folds':12,'prediction_rows_checked':len(predictions),
            'baseline_models_reloaded_and_predictions_verified':baseline_models,
            'generated_feature_files_checked':generated_files,'augmented_models_refitted_and_reproduced':2,
            'outer_test_conditions_used_for_generation':0,'heldout_rows_used_to_fit_transforms_or_gaussians':0,
            'same_anchors_labels_and_eye_features_across_arms':True,'ratio_selection_recomputed_from_inner_only':True,
            'all_dataset_code_and_split_hashes_match':True}


def figures(baseline_summary,fixed_summary,predictions):
    out=REPORT/'figures';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'figure.dpi':160,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(8,4.7));x=np.arange(3);width=.34
    for offset,model,color in [(-width/2,'svm_rbf','#257A9B'),(width/2,'random_forest','#D18B32')]:
        selected=baseline_summary[baseline_summary.model==model].set_index('modality').loc[['eeg','eye','fused']]
        bars=ax.bar(x+offset,100*selected.balanced_accuracy_mean,width,yerr=100*selected.balanced_accuracy_sd,
                    label='SVM-RBF' if model=='svm_rbf' else 'Random Forest',color=color,capsize=3)
        ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
    ax.set_xticks(x,['EEG (153)','Eye (22)','EEG + eye (175)']);ax.set_ylim(0,100)
    ax.axhline(100/3,color='gray',ls='--',lw=1,label='Chance balanced accuracy')
    ax.set_ylabel('Balanced accuracy (%)');ax.set_title('Real-only LOSO: equal mean over 12 subjects')
    ax.legend(loc='upper left',fontsize=8);fig.text(.5,.01,'Error bars: SD across held-out subjects. Subject-specific calibration is retained.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,1));fig.savefig(out/'stage6_baselines.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),sharey=True)
    arms=['duplicate','gaussian_class_subject','gaussian_class_subject_eye']
    colors=['#7B8492','#426A9D','#3B916D'];labels=['Duplicate','Gaussian: class + subject','Gaussian: class + subject + eye']
    for ax,model in zip(axes,['svm_rbf','random_forest']):
        sub=fixed_summary[fixed_summary.model==model]
        for index,(arm,color,label) in enumerate(zip(arms,colors,labels)):
            values=sub[sub.arm==arm].set_index('ratio').loc[[.25,.5]]
            ax.bar(np.arange(2)+(index-1)*.24,values.balanced_accuracy_mean*100,.24,label=label,color=color)
        base=baseline_summary[(baseline_summary.model==model)&(baseline_summary.modality=='fused')].iloc[0].balanced_accuracy_mean*100
        ax.axhline(base,color='black',ls='--',label=f'Real only: {base:.1f}%')
        ax.set_xticks([0,1],['+25% training rows','+50% training rows']);ax.set_ylim(0,100)
        ax.set_title('SVM-RBF' if model=='svm_rbf' else 'Random Forest');ax.legend(fontsize=7,loc='upper left')
    axes[0].set_ylabel('Balanced accuracy (%)')
    fig.suptitle('Fused classification: average seeds within each subject, then average 12 subjects')
    fig.tight_layout();fig.savefig(out/'stage7_augmentation.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8,3.6))
    for ax,model in zip(axes,['svm_rbf','random_forest']):
        subset=predictions[(predictions.arm=='real')&(predictions.modality=='fused')&(predictions.model==model)]
        matrix=np.zeros((3,3),int)
        for y,p in zip(subset.y_true,subset.y_pred):matrix[y,p]+=1
        ax.imshow(matrix,cmap='Blues')
        for i in range(3):
            for j in range(3):ax.text(j,i,str(matrix[i,j]),ha='center',va='center')
        ax.set_xticks(range(3),['Tutorial','Low','High']);ax.set_yticks(range(3),['Tutorial','Low','High'])
        ax.set_xlabel('Predicted');ax.set_ylabel('True');ax.set_title(model)
    fig.suptitle('Fused real-only: pooled held-out counts (704 samples)')
    fig.tight_layout();fig.savefig(out/'stage6_confusion_counts.png');plt.close(fig)


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    config,schema,splits,data=load_inputs()
    results=[];frames=[];baseline=[];augmented=[];search=[];selection=[]
    for fold in splits['folds']:
        directory=RUN/fold['fold_id']
        result=json.loads((directory/'results.json').read_text(encoding='utf-8'))
        assert result['status']=='complete';results.append(result)
        frames.append(pd.read_csv(directory/'test_predictions.tsv',sep='\t'))
        for record in result['baseline']:baseline.append({'fold_id':fold['fold_id'],'subject':fold['outer_test']['subjects'][0],**record})
        for record in result['augmentation']:augmented.append({'fold_id':fold['fold_id'],'subject':fold['outer_test']['subjects'][0],**record})
        for record in result['ratio_selections']:selection.append({'fold_id':fold['fold_id'],**record})
        search.extend(json.loads((directory/'classifier_search.json').read_text()))
    predictions=pd.concat(frames,ignore_index=True)
    checks=validate_outputs(config,schema,splits,data,results,predictions)
    write_json(REPORT/'validation.json',checks)
    base=pd.DataFrame(baseline);aug=pd.DataFrame(augmented)
    save(base.drop(columns=['params','confusion_matrix']),'stage6_per_subject.tsv')
    save(aug.drop(columns=['params','confusion_matrix']),'stage7_per_subject_seed.tsv')
    save(predictions,'all_outer_test_predictions.tsv')
    save(pd.DataFrame(search).drop(columns=['params']),'stage6_inner_search_scores.tsv')
    write_json(REPORT/'stage6_classifier_search.json',search)
    write_json(REPORT/'inner_ratio_selections.json',selection)
    baseline_summary=summarize(base,['model','modality'])
    save(baseline_summary,'stage6_summary.tsv')
    averaged=aug.groupby(['fold_id','subject','model','arm','ratio'],as_index=False)[METRICS].mean()
    save(averaged,'stage7_seed_averaged_per_subject.tsv')
    fixed_summary=summarize(averaged,['model','arm','ratio'])
    save(fixed_summary,'stage7_fixed_ratio_summary.tsv')
    selected=[];comparison=[]
    for row in selection:
        if not row['arm'].startswith('gaussian'):continue
        fold=row['fold_id'];model=row['model'];arm=row['arm'];ratio=row['selected_ratio']
        g=averaged[(averaged.fold_id==fold)&(averaged.model==model)&(averaged.arm==arm)&(averaged.ratio==ratio)].iloc[0]
        d=averaged[(averaged.fold_id==fold)&(averaged.model==model)&(averaged.arm=='duplicate')&(averaged.ratio==ratio)].iloc[0]
        b=base[(base.fold_id==fold)&(base.model==model)&(base.modality=='fused')].iloc[0]
        selected.append({'fold_id':fold,'subject':g.subject,'model':model,'arm':arm,'selected_ratio':ratio,
                         **{m:float(g[m]) for m in METRICS},
                         **{m+'_duplicate':float(d[m]) for m in METRICS},
                         **{m+'_real':float(b[m]) for m in METRICS}})
    selected=pd.DataFrame(selected)
    save(selected,'stage7_inner_selected_per_subject.tsv')
    selected_summary=summarize(selected,['model','arm'])
    for (model,arm),group in selected.groupby(['model','arm']):
        for reference in ['real','duplicate']:
            difference=group.balanced_accuracy.to_numpy()-group['balanced_accuracy_'+reference].to_numpy()
            low,high=mean_interval(difference)
            rounded=np.round(difference,12)
            p=1. if np.all(rounded==0) else float(wilcoxon(rounded,alternative='two-sided',method='auto').pvalue)
            comparison.append({'model':model,'arm':arm,'reference':reference,'n_subjects':len(group),
                'mean_delta_balanced_accuracy':float(difference.mean()),'ci95_low':low,'ci95_high':high,
                'subjects_improved':int((difference>1e-12).sum()),'subjects_worse':int((difference<-1e-12).sum()),
                'wilcoxon_p_raw':p})
        mask=(selected_summary.model==model)&(selected_summary.arm==arm)
        selected_summary.loc[mask,'matched_duplicate_balanced_accuracy_mean']=group.balanced_accuracy_duplicate.mean()
        selected_summary.loc[mask,'real_balanced_accuracy_mean']=group.balanced_accuracy_real.mean()
        selected_summary.loc[mask,'ratio25_selected_folds']=int((group.selected_ratio==.25).sum())
        selected_summary.loc[mask,'ratio50_selected_folds']=int((group.selected_ratio==.5).sum())
    order=np.argsort([r['wilcoxon_p_raw'] for r in comparison]);running=0.
    for rank,index in enumerate(order):
        running=max(running,min(1.,(len(order)-rank)*comparison[index]['wilcoxon_p_raw']))
        comparison[index]['wilcoxon_p_holm']=running
    comparisons=pd.DataFrame(comparison)
    save(comparisons,'stage7_exploratory_paired_comparisons.tsv')
    save(selected_summary,'stage7_inner_selected_summary.tsv')
    figures(baseline_summary,fixed_summary,predictions)
    audit=[a for r in results for a in r['augmentation_audit'] if a['phase']=='outer' and a['arm'].startswith('gaussian')]
    clipped=sum(a['clipped_eeg_cells'] for a in audit)/sum(a['total_generated_eeg_cells'] for a in audit)
    manifest=json.loads((RUN/'run_manifest.json').read_text())
    summary={'status':'complete','stages':[6,7],'protocol':'12-fold nested LOSO; equal subject weighting',
        'dataset_rows':len(data),'subjects':12,'dataset_sha256':schema['dataset_sha256'],
        'baseline_outer_models':len(base),'augmentation_outer_models':len(aug),
        'augmentation_inner_models':sum(len(r['inner_augmentation_scores']) for r in results),
        'baseline_inner_grid_fits':len(search),'augmentation_seeds':config['augmentation_seeds'],
        'gaussian_outer_clipped_cell_fraction':clipped,'training_wall_seconds':manifest['wall_seconds'],
        'stage6_summary':baseline_summary.to_dict(orient='records'),
        'stage7_fixed_ratio_summary':fixed_summary.to_dict(orient='records'),
        'stage7_inner_selected_summary':selected_summary.to_dict(orient='records'),
        'exploratory_comparisons':comparison,'validation':checks,
        'interpretation_limits':[
            'QC, tutorial label and per-subject calibration are inherited from stages 3-5; these are not emotion or calibration-free results.',
            'This is an adapted pipeline evaluated with LOSO, not an exact reproduction of the paper numerical accuracy.',
            'Stage7 classifier hyperparameters are frozen from the real-only inner search; augmentation arms are not independently retuned.',
            'Gaussian controls generate tabular EEG in log/z-score space; exact derived-feature algebra is not enforced.',
            'Gaussian eye conditioning uses only selected real training eye vectors. No test-person identity or test eye vector enters generation.',
            'Seed metrics are averaged within subject before averaging subjects. Seeds are not independent subjects.',
            'Bootstrap intervals resample 12 subject scores without refitting models. LOSO training sets overlap; intervals and Wilcoxon tests are exploratory.',
            'Holm correction covers the eight inner-selected Gaussian-vs-real/duplicate comparisons. Fixed-ratio tables are descriptive.',
            'Outer results must not be used to choose later FM architecture or hyperparameters. Those decisions use inner validation only.']}
    write_json(REPORT/'results_summary.json',summary)
    lines=['گزارش مراحل ۶ و ۷','',
        'داده: ۷۰۴ پنجره از ۱۲ فرد. کلاس‌ها: تمرین، بار کم، بار زیاد.',
        'پروتکل: ۱۲ دور LOSO؛ معیار اصلی میانگین Balanced Accuracy با وزن برابر افراد است.',
        'در هر دور ۹ فرد آموزش داخلی، ۲ فرد validation و ۱ فرد آزمون داریم؛ برازش نهایی با ۱۱ فرد غیرآزمون انجام شده است.',
        'SVM-RBF با ۱۲ ترکیب C و gamma؛ Random Forest با ۵۰۰ درخت و ۸ ترکیب تنظیمات. class_weight=balanced.',
        'انتخاب تنظیمات با میانگین فردی validation؛ تمام تبدیل‌ها فقط روی داده واقعی آموزش برازش شده‌اند.',
        '', 'مرحله ۶ — فقط داده واقعی: مقدارها درصد و به صورت میانگین ± انحراف معیار بین افراد هستند.']
    for row in baseline_summary.itertuples():
        lines.append(f'{row.model} | {row.modality} | Accuracy={100*row.accuracy_mean:.2f} | BA={100*row.balanced_accuracy_mean:.2f} ± {100*row.balanced_accuracy_sd:.2f} | Macro-F1={100*row.macro_f1_mean:.2f}')
    lines+=['','مرحله ۷ — طبقه‌بند نهایی EEG+چشم:',
        'شاخه‌ها: تکرار، Gaussian شرطی کلاس+فرد، Gaussian شرطی کلاس+فرد+چشم؛ نسبت‌های ۲۵٪ و ۵۰٪ و سه seed برابر 11,22,33.',
        'تعداد و الگوی anchorها، کلاس و چشم میان شاخه‌ها دقیقاً یکسان است. فقط EEG عوض می‌شود.',
        'Gaussian از covariance shrinkage نوع Ledoit-Wolf استفاده می‌کند؛ نسخه چشم از توزیع Gaussian مشترک، شرطی تحلیلی می‌سازد.',
        'پارامترهای طبقه‌بند برای مقایسه افزایش داده از baseline واقعی ثابت مانده‌اند.',
        'نتایج زیر با نسبت انتخاب‌شده فقط در validation داخلی‌اند؛ تکرار متناظر دقیقاً همان نسبت را دارد.']
    for row in selected_summary.itertuples():
        lines.append(f'{row.model} | {row.arm} | BA={100*row.balanced_accuracy_mean:.2f} | تکرار متناظر={100*row.matched_duplicate_balanced_accuracy_mean:.2f} | واقعی={100*row.real_balanced_accuracy_mean:.2f}')
    lines+=['','مقایسه اکتشافی جفتی با تکرار متناظر — واحد اختلاف: واحد درصد:']
    for row in comparisons[comparisons.reference=='duplicate'].itertuples():
        lines.append(f'{row.model} | {row.arm} | ΔBA={100*row.mean_delta_balanced_accuracy:+.2f} | CI95=[{100*row.ci95_low:+.2f}, {100*row.ci95_high:+.2f}] | بهتر در {row.subjects_improved}/12 فرد | p(Holm)={row.wilcoxon_p_holm:.4f}')
    lines+=['',f'زمان اجرای کامل آموزش‌ها: {manifest["wall_seconds"]/60:.2f} دقیقه؛ این عدد شامل زمان پیاده‌سازی و بررسی گزارش نیست.',
        f'{len(search)} برازش داخلی انتخاب تنظیمات، {len(base)} مدل baseline نهایی و {len(aug)} مدل افزایش داده نهایی انجام شد.',
        f'حدود {100*clipped:.2f}٪ از مؤلفه‌های EEG Gaussian به بازه همان داده واقعی آموزش محدود شدند.',
        'کنترل‌ها: همه ۱۲ fold، تمام پیش‌بینی‌ها، ۷۲ مدل baseline ذخیره‌شده و فایل‌های افزایش داده بررسی شدند؛ دو مدل افزایش داده از فایل ذخیره‌شده دوباره برازش و نتیجه عیناً بازتولید شد.',
        '', 'محدودیت‌ها:',
        'کلاس tutorial از تمرین آمده است؛ baseline استراحت یا احساس نیست. کالیبراسیون بدون برچسب هر فرد و پیش‌پردازش آفلاین حفظ شده‌اند.',
        'مقایسه مدل‌ها از pipeline اصلاح‌شده است و نباید عدد بازتولید دقیق مقاله نامیده شود.',
        'Gaussian ویژگی تولید می‌کند؛ روابط جبری تمام ویژگی‌های مشتق را تضمین نمی‌کند و سیگنال EEG خام تولید نمی‌شود.',
        'سه seed ابتدا درون هر فرد میانگین شده‌اند؛ حجم نمونه آماری همچنان ۱۲ فرد است.',
        'CI از bootstrap افراد بدون بازآموزی آمده است و داده‌های آموزش foldها هم‌پوشانی دارند؛ آزمون‌های آماری اکتشافی‌اند.',
        'هیچ Flow Matching، DDPM یا مولد عصبی آموزش داده نشده است. تصمیم‌های مرحله بعد باید با validation داخلی گرفته شوند.',
        '', 'فایل‌ها:',
        'stage6_summary.tsv: جدول baselineها',
        'stage7_fixed_ratio_summary.tsv: تمام نسبت‌های ازپیش‌تعیین‌شده',
        'stage7_inner_selected_summary.tsv: نتیجه نسبت انتخاب‌شده در validation',
        'all_outer_test_predictions.tsv: تمام پیش‌بینی‌ها با شناسه نمونه و فرد',
        'validation.json: بررسی صحت و عدم ورود داده آزمون به آموزش/تولید',
        'figures/: نمودارها',
        'artifacts/stages_6_7_v1/: مدل‌های baseline، تنظیمات، داده‌های افزوده و گزارش هر fold']
    (REPORT/'completion_report_fa.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_json(REPORT/'report_sha256.json',{p.relative_to(ROOT).as_posix():sha256(p) for p in REPORT.rglob('*') if p.is_file() and p.name!='report_sha256.json'})
    print('VALIDATION',json.dumps(checks,ensure_ascii=False))
    print('BASELINES\n',baseline_summary[['model','modality','accuracy_mean','balanced_accuracy_mean','macro_f1_mean']].to_string(index=False))
    print('INNER-SELECTED AUGMENTATION\n',selected_summary[['model','arm','balanced_accuracy_mean','matched_duplicate_balanced_accuracy_mean','real_balanced_accuracy_mean']].to_string(index=False))
    print('PAIRED VS DUPLICATION\n',comparisons[comparisons.reference=='duplicate'].to_string(index=False))


if __name__=='__main__':
    main()
