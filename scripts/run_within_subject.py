"""Within-person EEG/eye baselines: 6s, paper-style 3s, and trial-grouped 3s.

Uses real data only. No existing LOSO generator or classifier is reused.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / 'src/vendor/booth_004/analysis_pipeline'
sys.path.insert(0, str(VENDOR))
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold
from threadpoolctl import threadpool_limits
from stage6_train_classic_ml import _model_registry, _sample_param_grid, _build_pipeline, _stable_seed_from_text
from prepare_reference_pipeline import sha256, write_json

RUN = ROOT / 'artifacts/within_subject_v1'
REPORT = ROOT / 'reports/within_subject_v1'
PROTOCOLS = ['six_seconds_trial80', 'overlap3_seconds_window80_paper', 'overlap3_seconds_trial80']
MODELS = ['logreg', 'svm', 'rf']
METRICS = ['accuracy', 'balanced_accuracy', 'macro_f1']


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_data():
    schema = read_json(ROOT / 'data/processed/feature_schema_v1.json')
    six = pd.read_csv(ROOT / schema['dataset_path'], sep='\t').set_index('sample_id', drop=False)
    three = pd.read_csv(ROOT / 'data/processed/workload_3class_eeg_eye_3s_within_v1.tsv', sep='\t').set_index('sample_id', drop=False)
    assert len(six) == 704 and six.index.is_unique and three.index.is_unique
    return schema, six, three


def split_indices(frame, seed, grouped, n_folds=None):
    """Stratify unique parent trials before expanding to their windows."""
    units = frame.drop_duplicates('trial_id') if grouped else frame
    assert units.groupby('trial_id').class_id.nunique().max() == 1
    if n_folds is None:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=.2, random_state=seed)
    else:
        count = min(n_folds, int(units.class_id.value_counts().min()))
        if count < 2:
            raise ValueError('Insufficient class support for inner CV')
        splitter = StratifiedKFold(n_splits=count, shuffle=True, random_state=seed)
    for a,b in splitter.split(np.zeros(len(units)), units.class_id):
        if grouped:
            train = frame[frame.trial_id.isin(units.iloc[a].trial_id)]
            test = frame[frame.trial_id.isin(units.iloc[b].trial_id)]
        else:
            train, test = frame.iloc[a], frame.iloc[b]
        yield train.index.tolist(), test.index.tolist()


def partition_audit(train, test):
    assert set(train.index).isdisjoint(test.index)
    assert set(train.participant_id) == set(test.participant_id) and train.participant_id.nunique() == 1
    shared = sorted(set(train.trial_id) & set(test.trial_id))
    overlaps = []
    for r in test.itertuples():
        siblings = train[train.trial_id.eq(r.trial_id)]
        if ((siblings.epoch_start_s < r.epoch_end_s-1e-6) & (siblings.epoch_end_s > r.epoch_start_s+1e-6)).any():
            overlaps.append(r.sample_id)
    return {'shared_trial_ids': shared, 'shared_trial_count': len(shared),
            'test_windows_overlapping_train_time': overlaps,
            'test_windows_overlapping_train_time_count': len(overlaps),
            'test_rows': len(test), 'train_rows': len(train),
            'test_rows_overlapping_fixed_unlabeled_calibration': int(test.calibration_overlap.sum())}


def build_splits(schema, six, three):
    plans = []
    for subject in schema['subjects']:
        a = six[six.participant_id.eq(subject)]
        b = three[three.participant_id.eq(subject)]
        seed = _stable_seed_from_text(subject, 42)
        train6, test6 = next(split_indices(a, seed, True))
        for protocol in PROTOCOLS:
            if protocol == 'six_seconds_trial80':
                frame = a; tr, te = train6, test6
            elif protocol == 'overlap3_seconds_trial80':
                frame = b
                tr = b[b.parent_sample_id.isin(train6)].index.tolist()
                te = b[b.parent_sample_id.isin(test6)].index.tolist()
            else:
                frame = b; tr, te = next(split_indices(frame, seed, False))
            train, test = frame.loc[tr], frame.loc[te]
            assert set(train.class_id) == set(test.class_id) == {0,1,2}
            audit = partition_audit(train, test)
            if protocol != 'overlap3_seconds_window80_paper':
                assert audit['shared_trial_count'] == 0
                assert audit['test_windows_overlapping_train_time_count'] == 0
            plans.append({'participant_id':subject,'protocol':protocol,'seed':seed,
                          'train_ids':tr,'test_ids':te,'audit':audit})
    return plans


def metrics(y, prediction):
    return {'accuracy':float(accuracy_score(y,prediction)),
            'balanced_accuracy':float(balanced_accuracy_score(y,prediction)),
            'macro_f1':float(f1_score(y,prediction,labels=[0,1,2],average='macro',zero_division=0)),
            'confusion_matrix':confusion_matrix(y,prediction,labels=[0,1,2]).tolist()}


def run_task(plan, modality):
    start = time.perf_counter()
    schema, six, three = load_data()
    frame = six if plan['protocol'] == 'six_seconds_trial80' else three
    train, test = frame.loc[plan['train_ids']], frame.loc[plan['test_ids']]
    columns = schema['features'][modality]
    assert not any(c.startswith('ecg_') for c in columns)
    directory = RUN / plan['protocol'] / plan['participant_id'] / modality
    directory.mkdir(parents=True, exist_ok=True)
    completed = directory / 'results.json'
    if completed.exists():
        result = read_json(completed)
        for r in result['records']:
            assert sha256(directory / r['model_file']) == r['model_sha256']
        return result
    grouped = plan['protocol'] != 'overlap3_seconds_window80_paper'
    registry = _model_registry(42, 'cpu')
    registry['rf']['estimator'].set_params(n_jobs=1)
    args = argparse.Namespace(clip_lower_quantile=.01, clip_upper_quantile=.99)
    records = []
    with threadpool_limits(limits=1):
        for name in MODELS:
            path = directory / (name+'.json')
            if path.exists():
                record = read_json(path)
                assert sha256(directory / record['model_file']) == record['model_sha256']
                records.append(record)
                continue
            model_spec = registry[name]
            # Match the archived code's candidate-grid cap and seed convention.
            grid = _sample_param_grid(model_spec['grid'], 6, 42+1+len(name)+len('none'))
            scores = []
            for attempt, params in enumerate(grid, 1):
                inner = []
                # The paper varies the CV seed by candidate; retain that convention.
                for tr, va in split_indices(train, 43+attempt, grouped, n_folds=3):
                    fit, valid = train.loc[tr], train.loc[va]
                    check = partition_audit(fit, valid)
                    if grouped:
                        assert check['shared_trial_count'] == 0
                    pipe = _build_pipeline(args, clone(model_spec['estimator']).set_params(**params), 'passthrough')
                    pipe.fit(fit[columns].to_numpy(), fit.class_id.to_numpy())
                    pred = pipe.predict(valid[columns].to_numpy())
                    inner.append({'fit_ids':tr,'validation_ids':va,'audit':check,
                                  **metrics(valid.class_id.to_numpy(),pred)})
                scores.append({'params':params,'inner_balanced_accuracy':float(np.mean([x['balanced_accuracy'] for x in inner])),
                               'folds':inner})
            best = max(range(len(scores)), key=lambda i:scores[i]['inner_balanced_accuracy'])
            selection = {'model':name,'selected_index':best,'candidates':scores,
                         'selection_data':'inner real training-partition CV only'}
            write_json(directory / (name+'_selection_frozen.json'), selection)
            pipe = _build_pipeline(args, clone(model_spec['estimator']).set_params(**grid[best]), 'passthrough')
            pipe.fit(train[columns].to_numpy(),train.class_id.to_numpy())
            pred = pipe.predict(test[columns].to_numpy())
            model_path = directory / (name+'.joblib')
            joblib.dump({'pipeline':pipe,'feature_columns':columns,'fit_ids':train.index.tolist(),
                         'protocol':plan['protocol'],'participant_id':plan['participant_id'],
                         'selected_params':grid[best]}, model_path, compress=3)
            replay = joblib.load(model_path)['pipeline'].predict(test[columns].to_numpy())
            np.testing.assert_array_equal(pred,replay)
            record = {'participant_id':plan['participant_id'],'protocol':plan['protocol'],'modality':modality,
                      'model':name,'params':grid[best],'n_features':len(columns),'n_train':len(train),'n_test':len(test),
                      'test_ids':test.index.tolist(),'y_true':test.class_id.to_numpy().tolist(),
                      'y_pred':np.asarray(pred,int).tolist(),'evaluation_data':'real_only',
                      'model_file':model_path.name,'model_sha256':sha256(model_path),
                      **metrics(test.class_id.to_numpy(),pred)}
            write_json(path,record);records.append(record)
    result = {'status':'complete','participant_id':plan['participant_id'],'protocol':plan['protocol'],
              'modality':modality,'records':records,'seconds':time.perf_counter()-start}
    write_json(completed,result)
    return result


def summarize(plans):
    records=[]
    for plan in plans:
        for modality in ['fused','eeg']:
            path=RUN/plan['protocol']/plan['participant_id']/modality/'results.json'
            if path.exists(): records.extend(read_json(path)['records'])
    raw=pd.DataFrame(records)
    if raw.empty: return
    summary=[]
    for key,group in raw.groupby(['protocol','modality','model']):
        item=dict(zip(['protocol','modality','model'],key));item['subjects']=len(group)
        for metric in METRICS:
            values=group[metric].to_numpy();rng=np.random.default_rng(42)
            ci=np.quantile(rng.choice(values,(10000,len(values)),replace=True).mean(1),[.025,.975])
            item[metric+'_mean']=float(values.mean());item[metric+'_sd']=float(values.std(ddof=1))
            item[metric+'_ci95']=ci.tolist()
        summary.append(item)
    write_json(REPORT/'results_summary.json',{'status':'complete' if len(records)==216 else 'partial',
        'records':records,'summary':summary,'generator_training_performed':False,
        'interpretation':'Paper-style overlapping-window scores are not independent-trial generalization.',
        'preprocessing':'Paper model pipeline: median imputation, 1-99% train quantile clipping, RobustScaler, variance filter. Fixed unlabeled recording calibration retained upstream.',
        'features':{'fused':175,'eeg':153},'classifiers':['logreg','svm','rf'],
        'paper_url':'https://www.mdpi.com/2306-5354/13/7/820'})
    raw.drop(columns=['test_ids','y_true','y_pred','confusion_matrix']).to_csv(REPORT/'per_subject.tsv',sep='\t',index=False)
    pd.DataFrame(summary).to_csv(REPORT/'summary.tsv',sep='\t',index=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--subject')
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    if not 1<=args.jobs<=4: raise ValueError('Use 1-4 workers.')
    schema,six,three=load_data();plans=build_splits(schema,six,three)
    RUN.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    inputs=[Path(__file__),ROOT/'data/processed/feature_schema_v1.json',ROOT/schema['dataset_path'],
            ROOT/'data/processed/workload_3class_eeg_eye_3s_within_v1.tsv',VENDOR/'stage6_train_classic_ml.py']
    config={'hashes':{str(p):sha256(p) for p in inputs},'models':MODELS,'protocols':PROTOCOLS,
            'modalities':['fused','eeg'],'seed':42,'runtime':{k:importlib.metadata.version(k) for k in ['numpy','pandas','scikit-learn','scipy','joblib']}}
    manifest_path=RUN/'run_manifest.json'
    manifest=read_json(manifest_path) if manifest_path.exists() else {'config':config,'created_utc':datetime.now(timezone.utc).isoformat()}
    assert manifest['config']==config,'Frozen run configuration changed.'
    split_path=RUN/'splits.json'
    if split_path.exists(): assert read_json(split_path)==plans
    else: write_json(split_path,plans)
    write_json(REPORT/'partition_audit.json', [{'protocol':p['protocol'],'participant_id':p['participant_id'],**p['audit']} for p in plans])
    manifest['status']='prepared' if args.prepare_only else 'running';write_json(manifest_path,manifest)
    print('Frozen',len(plans),'participant/protocol splits; rows:',len(six),len(three),flush=True)
    if args.prepare_only: return
    tasks=[(p,m) for p in plans if not args.subject or p['participant_id']==args.subject for m in ['fused','eeg']]
    if not tasks: raise ValueError('No matching subject')
    start=time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures=[pool.submit(run_task,p,m) for p,m in tasks]
            for n,future in enumerate(as_completed(futures),1):
                r=future.result()
                print(f"DONE {n}/{len(tasks)} {r['participant_id']} {r['protocol']} {r['modality']}",flush=True)
        summarize(plans)
        manifest.update(status=read_json(REPORT/'results_summary.json')['status'],
                        finished_utc=datetime.now(timezone.utc).isoformat(),seconds_this_invocation=time.perf_counter()-start)
    except BaseException as exc:
        manifest.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc))
        write_json(manifest_path,manifest);raise
    write_json(manifest_path,manifest)
    print(manifest['status'],round(manifest['seconds_this_invocation'],1),'seconds',flush=True)


if __name__=='__main__':
    main()
