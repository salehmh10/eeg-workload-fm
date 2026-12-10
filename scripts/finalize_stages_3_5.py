"""Audit the executed pipeline and freeze the paired dataset and nested splits.

This script never trains a model and never fits a feature transform.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_reference_pipeline import ROOT, REPORT, RUN, REFERENCE, VENDOR, sha256, write_json

A = ROOT / 'artifacts/adapted_preprocessing_v1'
PROCESSED = ROOT / 'data/processed'
SPLITS = ROOT / 'data/splits'
QUALITY = ['pupil_valid_coverage_ratio','pupil_conf_mean','pupil_low_conf_ratio']
LABELS = {'tutorial':0,'low':1,'high':2}
LOW = {'0.6-1.5','1.5-2.4','2.4-3.3'}
HIGH = {'3.3-4.2','4.2-5.1','5.1-6.0'}


def read_tsv(path):
    return pd.read_csv(path, sep='\t').copy()


def save_tsv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep='\t', index=False, float_format='%.17g', na_rep='n/a', lineterminator='\n')


def assign_labels(frame):
    # Match the archived stage6 order: map tutorial first, then omit main Q7.
    tutorial = frame.is_tutorial.astype(str).str.lower().eq('true')
    return pd.Series(np.select([tutorial,frame.difficulty_bin.isin(LOW),frame.difficulty_bin.isin(HIGH)],
                              ['tutorial','low','high'],default='omit'), index=frame.index)


def is_overlap(start, end, base_start, base_end):
    return (start < base_end) & (end > base_start)


def partition(frame, subjects):
    part = frame[frame.participant_id.isin(subjects)]
    return {'subjects':sorted(subjects),'sample_ids':part.sample_id.tolist(),
            'n_samples':len(part),'class_counts':{str(k):int(v) for k,v in part.class_label.value_counts().items()}}


def generator_trial_split(frame, seed):
    rng = np.random.default_rng(seed)
    selected = []
    skipped = []
    for (subject, label), group in frame.groupby(['participant_id','class_label'],sort=True):
        # Calibration-overlapping trials stay on the training side. Use a 2 s
        # guard for the offline filter boundary; this is not a causal pipeline.
        eligible = group.loc[~group.calibration_guard_overlap, 'trial_id'].unique()
        all_trials = group.trial_id.unique()
        count = min(max(1, int(round(.2 * len(all_trials)))),len(eligible),len(all_trials)-1)
        if count > 0:
            selected.extend(rng.choice(eligible, size=count, replace=False).tolist())
        else:
            skipped.append({'subject':subject,'class':label,'reason':'no eligible non-calibration trial'})
    val = frame[frame.trial_id.isin(selected)]
    train = frame[~frame.trial_id.isin(selected)]
    return {'seed':seed,'validation_fraction_target':.2,
            'train_ids':train.sample_id.tolist(),'validation_ids':val.sample_id.tolist(),
            'train_class_counts':train.class_label.value_counts().to_dict(),
            'validation_class_counts':val.class_label.value_counts().to_dict(),
            'strata_without_validation':skipped,
            'calibration_exclusion':'No validation window may intersect calibration +/- 2 seconds.'}


def make_splits(frame, digest):
    subjects = sorted(frame.participant_id.unique())
    order = np.random.default_rng(42).permutation(subjects).tolist()
    folds=[]
    for fold_index, test in enumerate(subjects):
        position=order.index(test)
        inner_val=sorted([order[(position+1)%len(order)],order[(position+2)%len(order)]])
        outer_train=sorted(set(subjects)-{test})
        development=sorted(set(outer_train)-set(inner_val))
        dev_frame=frame[frame.participant_id.isin(development)]
        folds.append({'fold_id':f'loso_{test}', 'outer_train':partition(frame,outer_train),
                      'outer_test':partition(frame,[test]),'inner_train':partition(frame,development),
                      'inner_validation':partition(frame,inner_val),
                      'generator_early_stopping':generator_trial_split(dev_frame,42000+fold_index),
                      'final_refit':'After inner selection, refit on all outer_train at the selected epoch count. Never early-stop on outer_test.'})
    return {'version':1,'dataset_sha256':digest,'split_seed':42,'generator_seeds':[11,22,33],
            'strategy':'LOSO outer; two disjoint inner validation subjects; trial-grouped generator validation',
            'inner_assignment':'Seed-42 subject permutation; next two cyclic subjects. Each person is inner validation twice.',
            'subject_permutation':order,'fit_policy':{
                'early_stopping':'Fit all learned feature transforms and the generator on generator train_ids only.',
                'inner_selection':'After epoch selection, refit transforms and generator on inner_train; evaluate choices on inner_validation.',
                'outer_evaluation':'Freeze choices; refit transforms, generator and classifier on outer_train; score outer_test once.',
                'augmentation':'Use only real training eye features, class labels and subject IDs. No validation or test row supplies conditions.',
                'paired_comparison':'EEG-only, eye-only and fused classifiers use identical sample IDs and folds.'},'folds':folds}


def validate_splits(frame, manifest):
    all_ids=set(frame.sample_id)
    indexed=frame.set_index('sample_id')
    tested=[]
    inner_counts=Counter()
    for fold in manifest['folds']:
        tr=fold['outer_train'];te=fold['outer_test'];dev=fold['inner_train'];val=fold['inner_validation']
        assert not set(tr['subjects']) & set(te['subjects'])
        assert not set(dev['subjects']) & set(val['subjects'])
        assert set(dev['subjects']) | set(val['subjects']) == set(tr['subjects'])
        assert set(tr['sample_ids']).isdisjoint(te['sample_ids'])
        assert set(tr['sample_ids']) | set(te['sample_ids']) == all_ids
        assert set(dev['sample_ids']).isdisjoint(val['sample_ids'])
        assert set(dev['sample_ids']) | set(val['sample_ids']) == set(tr['sample_ids'])
        for part in [tr,te,dev,val]:
            actual=indexed.loc[part['sample_ids']]
            assert set(actual.participant_id) == set(part['subjects'])
            assert set(actual.class_label) == set(LABELS)
        gen=fold['generator_early_stopping']
        assert set(gen['train_ids']).isdisjoint(gen['validation_ids'])
        assert set(gen['train_ids']) | set(gen['validation_ids']) == set(dev['sample_ids'])
        train=indexed.loc[gen['train_ids']];valid=indexed.loc[gen['validation_ids']]
        assert set(train.trial_id).isdisjoint(valid.trial_id)
        assert not valid.calibration_guard_overlap.any()
        assert set(train.class_label) == set(LABELS)
        tested.extend(te['sample_ids']);inner_counts.update(val['subjects'])
    assert len(tested)==len(all_ids) and set(tested)==all_ids
    assert set(inner_counts.values())=={2}
    return {'folds_checked':len(manifest['folds']),'each_sample_outer_test_once':True,
            'outer_and_inner_subjects_disjoint':True,'generator_parent_trials_disjoint':True,
            'generator_validation_avoids_calibration_guard':True,'each_subject_inner_validation_twice':True}


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    for path in [PROCESSED,SPLITS,REPORT]: path.mkdir(parents=True,exist_ok=True)
    qc=json.loads((A/'reports/qc_dataset_summary.json').read_text())
    pre=read_tsv(A/'reports/preprocess_log.tsv')
    assert pre.eeg_status.eq('ok').all() and pre.pupil_status.eq('ok').all()
    assert pre.eeg_scale_factor_to_volts.eq(1.0).all()
    trials=read_tsv(A/'reports/trial_table_bids_arithmetic.tsv')
    epochs=read_tsv(A/'reports/epoch_manifest.tsv')
    fused=read_tsv(A/'features/features_fused_tutorial_baseline.tsv')
    assert not fused.epoch_id.duplicated().any()
    eeg=[c for c in fused if c.startswith('eeg_')]
    eye_all=[c for c in fused if c.startswith(('pupil_','gaze_'))]
    eye=[c for c in eye_all if c not in QUALITY]
    assert len(eeg)==153 and len(eye_all)==25 and len(eye)==22
    expected_subjects=set(qc['subjects_carried_forward_after_qc_by_modality']['eeg']) & set(qc['subjects_carried_forward_after_qc_by_modality']['pupil'])
    assert set(fused.participant_id)==expected_subjects
    for modality, columns in [('eeg',eeg),('pupil',eye_all)]:
        source=read_tsv(A/f'features/features_ml_{modality}_tutorial_baseline_preproc.tsv').set_index('epoch_id')
        joined=source.loc[fused.epoch_id,columns].to_numpy(float)
        np.testing.assert_allclose(joined,fused[columns].to_numpy(float),rtol=0,atol=0,equal_nan=True)
    fused['class_label']=assign_labels(fused)
    data=fused[fused.class_label.ne('omit')].copy().sort_values(['participant_id','epoch_start_s']).reset_index(drop=True)
    data.insert(0,'sample_id',data.epoch_id)
    data['class_id']=data.class_label.map(LABELS)
    data['calibration_start_s']=data.baseline_start_s_eeg
    data['calibration_end_s']=data.baseline_end_s_eeg
    data['calibration_overlap']=is_overlap(data.epoch_start_s,data.epoch_end_s,data.calibration_start_s,data.calibration_end_s)
    data['calibration_guard_overlap']=is_overlap(data.epoch_start_s,data.epoch_end_s,data.calibration_start_s-2,data.calibration_end_s+2)
    assert np.allclose(data.baseline_start_s_eeg,data.baseline_start_s_pupil)
    assert np.allclose(data.baseline_end_s_eeg,data.baseline_end_s_pupil)
    metadata=['sample_id','participant_id','trial_id','epoch_id','block','difficulty_bin','class_id','class_label',
              'epoch_start_s','epoch_end_s','epoch_duration_s','calibration_start_s','calibration_end_s',
              'calibration_overlap','calibration_guard_overlap']
    save_tsv(data[['sample_id','participant_id',*QUALITY]],REPORT/'eye_quality_only.tsv')
    data=data[metadata+eeg+eye]
    features=eeg+eye
    assert data[features].notna().all().all()
    assert np.isfinite(data[features].to_numpy(float)).all()
    assert data.epoch_duration_s.eq(6).all()
    for _,group in data.groupby('participant_id'):
        assert (group.epoch_start_s.to_numpy()[1:] >= group.epoch_end_s.to_numpy()[:-1]-1e-6).all()
    dataset=PROCESSED/'workload_3class_eeg_eye_v1.tsv'
    save_tsv(data,dataset)
    digest=sha256(dataset)
    log_columns=[c for c in eeg if (c.startswith(('eeg_abs_','eeg_var_','eeg_mean_power_','eeg_median_power_','eeg_hjorth_activity_')) or c=='eeg_fz_theta_abs') and not c.endswith('_delta_base')]
    schema={'version':1,'dataset_path':dataset.relative_to(ROOT).as_posix(),'dataset_sha256':digest,
            'rows':len(data),'subjects':sorted(expected_subjects),'classes':LABELS,
            'class_definition':{'tutorial':'All practice trials; the code calls these baseline. NOT resting-state.',
                                'low':sorted(LOW),'high':sorted(HIGH),'excluded':'Main difficulty 6.0-6.9 only'},
            'features':{'eeg':eeg,'eye':eye,'fused':features},'metadata_never_predictors':metadata,
            'eye_quality_excluded_from_models':QUALITY,'log_before_standardization':log_columns,
            'transform_policy':'src/fold_preprocessing.py: train-fitted log floors, medians and z-score; signed delta features are not logged.',
            'calibration':'Original feature baseline: 60 s before main-task start; overlaps tutorial. Subject-specific unlabeled calibration is used, including at test time.',
            'feature_constraints':[
                'highbeta overlaps beta; do NOT normalize all relative bands to sum to one.',
                'Ratio features are derived from ROI relative power; maintain these dependencies in a later generator.',
                'ROI RMS is the mean of channel RMS, so its square need not equal mean channel power.',
                'Variance and Hjorth activity are duplicate definitions; kept for reference schema, report redundancy.',
                'This is a feature dataset; generated features are not raw EEG signals.']}
    write_json(PROCESSED/'feature_schema_v1.json',schema)
    counts=data.groupby(['participant_id','class_label']).size().unstack(fill_value=0).reindex(columns=list(LABELS)).reset_index()
    counts['total']=counts[list(LABELS)].sum(axis=1)
    save_tsv(counts,REPORT/'sample_counts_by_subject_class.tsv')
    manifests=make_splits(data,digest)
    checks=validate_splits(data,manifests)
    assert make_splits(data,digest)==manifests
    write_json(SPLITS/'nested_loso_v1.json',manifests)
    split_rows=[]
    for fold in manifests['folds']:
        split_rows.append({'fold':fold['fold_id'],'test_subject':fold['outer_test']['subjects'][0],
                           'inner_validation_subjects':','.join(fold['inner_validation']['subjects']),
                           **{f'{k}_n':fold[k]['n_samples'] for k in ['outer_train','outer_test','inner_train','inner_validation']},
                           'generator_train_n':len(fold['generator_early_stopping']['train_ids']),
                           'generator_validation_n':len(fold['generator_early_stopping']['validation_ids'])})
    save_tsv(pd.DataFrame(split_rows),REPORT/'split_summary.tsv')
    official=json.loads((A/'features/split_manifest_tutorial_baseline.json').read_text())
    paper=[]
    for split in official['strategies']['group_holdout']:
        train=partition(data,split['train_participants']);test=partition(data,split['test_participants'])
        assert set(train['sample_ids']).isdisjoint(test['sample_ids'])
        assert set(train['sample_ids']) | set(test['sample_ids'])==set(data.sample_id)
        paper.append({**split,'train':train,'test':test})
    write_json(SPLITS/'reference_group_holdout_v1.json',{'dataset_sha256':digest,'splits':paper,
               'note':'Actual archived CLI emits default fractions 0.1 and 0.2 plus count=2, each repeated five times: 15 splits. The empty YAML fraction list is omitted from the CLI and does not disable its defaults.',
               'fixed_two_subject_count_split_ids':[s['split_id'] for s in paper if s['selection_mode']=='count']})
    # Audit timing and gross input outliers independently of the author loaders.
    audit_rows=[]
    for subject in sorted(trials.participant_id.unique()):
        base=ROOT/'data/raw'/subject
        side=json.loads((base/'pupil'/f'{subject}_task-arithmetic_eyetrack.json').read_text())
        pupil=pd.read_csv(base/'pupil'/f'{subject}_task-arithmetic_pupil.tsv',sep='\t',header=None,names=side['Columns'])
        bad=(~np.isfinite(pupil.pupil_size)) | (pupil.pupil_size<=0) | (pupil.pupil_size>1000)
        actual_t=pupil.time.to_numpy()+float(side['StartTime'])
        subset=trials[trials.participant_id.eq(subject)]
        audit_rows.append({'participant_id':subject,'trial_count':len(subset),'tutorial_trials':int(subset.is_tutorial.sum()),
                           'main_trials':int((~subset.is_tutorial).sum()),'eye_samples':len(pupil),
                           'eye_start_offset_s':float(side['StartTime']),'eye_first_eeg_time_s':float(actual_t[0]),
                           'eye_last_eeg_time_s':float(actual_t[-1]),'pupil_invalid_count':int(bad.sum()),
                           'pupil_over_1000_count':int((pupil.pupil_size>1000).sum()),
                           'pupil_invalid_with_confidence_ge_0_6':int((bad & pupil.confidence.ge(.6)).sum())})
        if subject in expected_subjects:
            clean=read_tsv(A/'derivatives/cleaned'/subject/'pupil'/f'{subject}_task-arithmetic_desc-preproc-pupil.tsv')
            assert abs(clean.time.iloc[0]-actual_t.min())<1e-6
            assert clean.pupil_size_clean.between(0,1000).all()
            subject_epochs=data[data.participant_id.eq(subject)]
            assert subject_epochs.epoch_start_s.min()>=actual_t.min()
            assert subject_epochs.epoch_end_s.max()<=actual_t.max()+.01
    save_tsv(pd.DataFrame(audit_rows),REPORT/'timing_and_raw_pupil_audit.tsv')
    selected_epochs=epochs.set_index('epoch_id').loc[data.epoch_id]
    assert selected_epochs.eeg_keep.all() and selected_epochs.pupil_keep.all()
    assert selected_epochs.eeg_samples.eq(1500).all() and selected_epochs.pupil_samples.eq(600).all()
    assert (selected_epochs.epoch_start_s.to_numpy()==data.epoch_start_s.to_numpy()).all()
    # Quantify the serialization error independently using the corrected values.
    x=data[eeg].to_numpy(float)
    lost=(x!=0)&(np.round(x,9)==0)
    constant=[c for c in features if data[c].nunique(dropna=True)<=1]
    precision={'nonzero_eeg_values_that_nine_decimal_format_would_erase':int(lost.sum()),
               'eeg_columns_affected':int(lost.any(axis=0).sum()),'all_zero_eeg_columns_in_corrected_data':int((x==0).all(axis=0).sum()),
               'constant_predictor_columns':constant,'serialization':'%.17g'}
    write_json(REPORT/'precision_audit.json',precision)
    calibration=data.groupby('participant_id').agg(calibration_start_s=('calibration_start_s','first'),
                  calibration_end_s=('calibration_end_s','first'),classified_windows_overlapping_calibration=('calibration_overlap','sum')).reset_index()
    save_tsv(calibration,REPORT/'calibration_overlap.tsv')
    raw_manifest=json.loads((REPORT/'raw_inventory_sha256.json').read_text())
    for item in raw_manifest['files']:
        path=ROOT/item['path']
        assert path.stat().st_size==item['bytes'] and sha256(path)==item['sha256'], f'Raw input changed: {path}'
    for path in REFERENCE.rglob('*'):
        if path.is_file(): assert sha256(path)==sha256(VENDOR/path.relative_to(REFERENCE))
    summary={'status':'data_stages_complete','stages_completed':[3,4,5],'dataset':'OpenNeuro ds007262 1.1.0',
             'reference_code':'0.0.4 / a26b91d; immutable','raw_files_unchanged':len(raw_manifest['files']),
             'raw_subjects':int(trials.participant_id.nunique()),'trials_before_qc':len(trials),
             'qc_union_subjects':len(pre),'paired_subjects':len(expected_subjects),'paired_rows_before_class_mapping':len(fused),
             'main_q7_rows_removed':int(fused.class_label.eq('omit').sum()),'final_samples':len(data),
             'class_counts':data.class_label.value_counts().to_dict(),'feature_counts':{'eeg':len(eeg),'eye':len(eye),'fused':len(features)},
             'window_seconds':6,'samples_per_window':{'eeg_per_channel':1500,'eye':600},'eeg_channels':19,
             'outer_folds':len(manifests['folds']),'reference_group_holdout_splits':len(paper),
             'preprocessing_errors':0,'nonfinite_predictor_cells':0,'classifiers_trained':0,'generators_trained':0,
             'full_data_transforms_fitted':False,'precision':precision,'split_checks':checks,
             'qc_rejections':qc['rejection_reasons_by_subject_by_modality'],
             'limitations':['Tutorial is the reference-code baseline class, not rest or an emotion.',
                 'Subject-independent evaluation uses unlabeled per-subject calibration that overlaps tutorial.',
                 'Offline continuous-record filtering and interpolation precede trial splitting; trial validation is for early stopping, not a fully independent generalization estimate.',
                 'Pupil >1000 native units is a fixed gross-error QC heuristic, not a calibrated physiological limit; report it and consider later sensitivity analysis.',
                 'Adapted preprocessing differs from the unmodified paper code; do not claim exact numerical reproduction of the paper accuracy.',
                 f'Only {len(expected_subjects)} paired subjects and {len(data)} rows remain; a large neural generator is not justified by sample size alone.']}
    write_json(REPORT/'stage_3_5_audit.json',summary)
    text=f'''گزارش تکمیل مراحل ۳، ۴ و ۵

دیتاست: OpenNeuro ds007262، نسخه 1.1.0. کد مرجع: 0.0.4.
مرحله ۳: بررسی نسخه، برچسب‌ها، زمان‌بندی چشم و EEG، کیفیت و منشأ فایل‌ها انجام شد.
۱۸ فرد و ۱۲۶۰ trial خام وجود دارد: برای هر فرد ۷ تمرینی و ۶۳ اصلی.
بعد از QC، اشتراک معتبر EEG و چشم شامل {len(expected_subjects)} فرد است.

مرحله ۴: فیلتر EEG با notch=50 Hz و bandpass=2–40 Hz، مرتبه ۳، مرجع میانگین و interpolation کانال بد طبق کد مقاله انجام شد. ICA خاموش است.
چشم: confidence >= 0.6، interpolation، هموارسازی 0.2 ثانیه و resampling=100 Hz.
پنجره‌ها ۶ ثانیه‌ای و بدون هم‌پوشانی‌اند؛ هر پنجره EEG دارای ۱۹×۱۵۰۰ و چشم ۶۰۰ نمونه دارد.
فایل نهایی {len(data)} ردیف، ۱۵۳ ویژگی EEG و ۲۲ ویژگی چشم دارد. سه ستون کیفیت چشم فقط در گزارش QC نگه داشته شدند.
تعداد کلاس‌ها: تمرین={int((data.class_label=='tutorial').sum())}، بار کم={int((data.class_label=='low').sum())}، بار زیاد={int((data.class_label=='high').sum())}.
هیچ NaN یا infinity در ۱۷۵ ویژگی نهایی نیست. Log، imputation و z-score در کد آماده‌اند و فقط در بخش آموزش هر fold برازش خواهند شد.

مرحله ۵: {len(manifests['folds'])} تقسیم LOSO ثابت ذخیره شد. در هر تقسیم ۱ فرد آزمون، ۲ فرد validation داخلی و ۹ فرد آموزش داخلی داریم.
برای توقف آموزش مولد نیز trialهای جدا ذخیره شده‌اند؛ پنجره‌های نزدیک بازه calibration وارد validation مولد نمی‌شوند.
Seed تقسیم=42 و seedهای مولد آینده=11,22,33. همه روش‌ها و modalityها باید از همین شناسه نمونه‌ها استفاده کنند.
خروجی واقعی کد مقاله {len(paper)} Group-holdout است: پنج تکرار برای هر کدام از fraction=0.1، fraction=0.2 و count=2؛ پنج تقسیم count=2 جدا مشخص شده‌اند.

اصلاحات ضروری و محدودیت‌ها:
۱) اجرای دست‌نخورده مقاله برای EEG سیزده فرد خطا داشت، ولی اجرای کلی success اعلام می‌کرد. علت heuristic تبدیل واحد پیش از حذف drift بود. در نسخه اصلاح‌شده، واحد اعلام‌شده BrainVision/FIF با تبدیل خود MNE استفاده می‌شود و scale اضافی اعمال نمی‌شود. هر ۱۶ فرد QC اولیه اکنون بدون خطا پردازش شد.
۲) ذخیره ویژگی با ۹ رقم اعشار، {int(lost.sum())} مقدار غیرصفر EEG را صفر می‌کرد. خروجی اصلی پروژه با ۱۷ رقم معنی‌دار ذخیره شد.
۳) داده مردمک مقادیر بسیار بزرگ و نامعتبر داشت. مقادیر خارج از 0 < diameter <= 1000 در واحد بومی، پیش از interpolation ماسک شدند و confidence آن‌ها صفر شد. واحد مردمک در metadata برابر n/a است و آن را میلی‌متر فرض نکردیم؛ این حد صرفاً یک قاعده محافظه‌کارانه QC است و از دقت طبقه‌بندی انتخاب نشده است.
۴) کلاس baseline کد مقاله از سؤال تمرینی ساخته شده، نه استراحت. نام آن در پروژه tutorial است. این مسئله طبقه‌بندی بار شناختی/مرحله تمرین است، نه احساسات.
۵) ویژگی‌های delta از ۶۰ ثانیه پیش از شروع بخش اصلی محاسبه می‌شوند؛ این بازه با تمرین هم‌پوشان است. بنابراین پروتکل از calibration بدون برچسب هر فرد، حتی فرد آزمون، استفاده می‌کند و نباید calibration-free نامیده شود.
۶) فیلتر و interpolation روی ضبط پیوسته، آفلاین‌اند. validation trial مولد برای early stopping است؛ معیار تعمیم اصلی، افراد کاملاً جدا در LOSO خواهند بود.
۷) به دلیل این اصلاحات، نتیجه آینده بازسازی همراه با اصلاح pipeline است و لزوماً عدد دقیق مقاله را بازتولید نمی‌کند.

داده اصلی: data/processed/workload_3class_eeg_eye_v1.tsv
فهرست دقیق ویژگی‌ها و قوانین: data/processed/feature_schema_v1.json
تقسیم اصلی: data/splits/nested_loso_v1.json
تقسیم‌های مرجع: data/splits/reference_group_holdout_v1.json
گزارش ماشین‌خوان: reports/stages_3_5/stage_3_5_audit.json
شمارش هر فرد و کلاس: reports/stages_3_5/sample_counts_by_subject_class.tsv
اجرای دست‌نخورده: artifacts/reference_preprocessing_v1
اجرای اصلاح‌شده: artifacts/adapted_preprocessing_v1

داده خام و کد مرجع تغییر نکردند؛ SHA-256 همه فایل‌های خام دوباره بررسی شد.
هیچ طبقه‌بند یا مولدی آموزش داده نشده است. مرحله بعد اجرای baseline روی این فایل‌ها است.
'''
    (REPORT/'completion_report_fa.txt').write_text(text,encoding='utf-8')
    write_json(REPORT/'validation.json',{'status':'PASS',**checks,'raw_sha256_verified':len(raw_manifest['files']),
               'reference_source_unchanged':True,'paired_feature_alignment_exact':True,'predictors_finite':True,
               'epochs_nonoverlapping':True,'eeg_samples_1500_and_eye_samples_600':True,'splits_deterministic':True,
               'dataset_sha256':digest})
    outputs=[dataset,PROCESSED/'feature_schema_v1.json',SPLITS/'nested_loso_v1.json',SPLITS/'reference_group_holdout_v1.json']
    write_json(REPORT/'output_sha256.json',{p.relative_to(ROOT).as_posix():sha256(p) for p in outputs})
    print(json.dumps({k:summary[k] for k in ['status','paired_subjects','final_samples','class_counts','feature_counts','outer_folds']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
