"""Fresh per-person FM for 6s and trial-grouped 3s; real-only held-out tests.

Run with the CUDA environment. Train and evaluation phases are resumable.
No old generator weights or held-out eye anchors are reused.
"""
from __future__ import annotations
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
from run_within_subject import load_data, split_indices, partition_audit, metrics, read_json
from prepare_reference_pipeline import sha256
from fold_preprocessing import FoldPreprocessor
from classic_experiments import ConditionalGaussian
from conditional_transformer_flow import FeatureCodec, generate_features, values, validation_loss
from medium_feature_flow import train_medium, nested_anchors
from feature_flow import shuffle_within_groups

NAME = 'within_medium_fm_v1'
RUN = ROOT/'artifacts'/NAME
REPORT = ROOT/'reports'/NAME
OLD = ROOT/'artifacts/within_subject_v1'
MODELS = ['logreg', 'svm', 'rf']


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)


def directory(plan): return RUN/plan['protocol']/plan['participant_id']


def prepare(config):
    schema, six, three = load_data()
    old_plans = read_json(OLD/'splits.json')
    plans = []
    for old in old_plans:
        if old['protocol'] not in config['protocols']: continue
        plan = copy.deepcopy(old)
        # The inner held-out trials are also identical across segmentations.
        parent = next(p for p in old_plans if p['participant_id']==plan['participant_id'] and p['protocol']=='six_seconds_trial80')
        parent_train = six.loc[parent['train_ids']]
        a, b = next(split_indices(parent_train, config['inner_split_seed'], True))
        frame = six if plan['protocol']=='six_seconds_trial80' else three
        if frame is six:
            plan['inner_fit_ids'], plan['validation_ids'] = a, b
        else:
            outer = frame.loc[plan['train_ids']]
            plan['inner_fit_ids'] = outer[outer.parent_sample_id.isin(a)].index.tolist()
            plan['validation_ids'] = outer[outer.parent_sample_id.isin(b)].index.tolist()
        fit, valid = frame.loc[plan['inner_fit_ids']], frame.loc[plan['validation_ids']]
        plan['inner_audit'] = partition_audit(fit, valid)
        assert not plan['inner_audit']['shared_trial_count']
        assert not plan['audit']['shared_trial_count']
        assert set(fit.class_id) == set(valid.class_id) == {0,1,2}
        assert fit.class_id.value_counts().min() >= 2
        assert set(plan['inner_fit_ids']) | set(plan['validation_ids']) == set(plan['train_ids'])
        assert set(plan['train_ids']).isdisjoint(plan['test_ids'])
        plans.append(plan)
    source = [Path(__file__), ROOT/'src/medium_feature_flow.py', ROOT/'configs/within_medium_fm_v1.json',
              ROOT/'src/feature_flow.py', ROOT/'src/conditional_transformer_flow.py',
              ROOT/'src/fold_preprocessing.py', ROOT/'src/classic_experiments.py',
              ROOT/'scripts/run_within_subject.py', OLD/'splits.json',
              ROOT/'data/processed/feature_schema_v1.json', ROOT/schema['dataset_path'],
              ROOT/'data/processed/workload_3class_eeg_eye_3s_within_v1.tsv']
    for p in plans:
        for model in MODELS: source.append(OLD/p['protocol']/p['participant_id']/'fused'/f'{model}.joblib')
    frozen = {'config':config, 'hashes':{str(p):sha256(p) for p in source}, 'plans':plans}
    path = RUN/'frozen_manifest.json'
    if path.exists(): assert read_json(path)==frozen, 'Frozen run changed'
    else: write_json(path, frozen)
    return schema, six, three, plans


def train_plan(plan, config, schema, frame, device):
    import torch
    root = directory(plan); done = root/'generation_complete.json'
    if done.exists():
        record = read_json(done)
        for file, digest in record['hashes'].items(): assert sha256(root/file)==digest
        return record
    started = time.perf_counter()
    columns = schema['features']['fused']
    phases = {'inner':frame.loc[plan['inner_fit_ids']], 'outer':frame.loc[plan['train_ids']]}
    valid = frame.loc[plan['validation_ids']]
    pre = {}; x = {}; codecs = {}; transforms = {}; all_records = []
    for phase, fit in phases.items():
        pre[phase] = FoldPreprocessor(columns, schema['log_before_standardization']).fit(fit)
        x[phase] = pre[phase].transform(fit)
        codecs[phase] = FeatureCodec(schema, pre[phase], x[phase])
        path = root/phase; path.mkdir(parents=True, exist_ok=True)
        joblib.dump({'preprocessor':pre[phase], 'codec':codecs[phase], 'fit_ids':fit.index.tolist()},
                    path/'generator_preprocessing.joblib', compress=3)
    y = lambda f: f.class_id.to_numpy(int)
    subjects = lambda f: f.participant_id.to_numpy()
    for seed in config['seeds']:
        epochs = None
        for phase, fit in phases.items():
            dest = root/phase/f'seed{seed}'; dest.mkdir(parents=True, exist_ok=True)
            val_data = (pre[phase].transform(valid), y(valid), subjects(valid)) if phase=='inner' else None
            model, mapping, info = train_medium(x[phase], y(fit), subjects(fit), codecs[phase], config,
                seed, device, dest/'generator.pt', epochs=epochs, validation=val_data)
            epochs = info['selected_epochs']
            anchors = nested_anchors(subjects(fit), y(fit), seed+10000)
            checks = {'phase':phase, 'seed':seed, 'fit_ids':fit.index.tolist(),
                      'validation_ids':valid.index.tolist() if phase=='inner' else [],
                      'test_ids':plan['test_ids'], 'training':info}
            pool_path = dest/'pools.npz'
            if not pool_path.exists():
                transformed, audit = generate_features(model, mapping, x[phase], y(fit), subjects(fit), anchors,
                    codecs[phase], seed+20000, **config['sampling'])
                raw = pre[phase].inverse_transform(transformed)
                # Keep the exact observed eye values, including missingness, for the classifier.
                raw[:,153:] = fit[columns].to_numpy()[anchors,153:]
                reduced = np.concatenate([codecs[phase].encode(x[phase]), x[phase][:,153:]], axis=1)
                gaussian = ConditionalGaussian(138, True).fit(reduced, subjects(fit), y(fit))
                gauss, gauss_audit = gaussian.generate(reduced, subjects(fit), y(fit), anchors, seed+30000)
                gdecoded, grepair = codecs[phase].decode(gauss[:,:138], x[phase][anchors])
                graw = pre[phase].inverse_transform(gdecoded)
                graw[:,153:] = fit[columns].to_numpy()[anchors,153:]
                zreal = codecs[phase].encode(x[phase]); zfake = codecs[phase].encode(transformed)
                fake_nn = NearestNeighbors(n_neighbors=1).fit(zreal).kneighbors(zfake)[0][:,0]
                real_nn = NearestNeighbors(n_neighbors=2).fit(zreal).kneighbors(zreal)[0][:,1]
                checks.update(fm=audit, gaussian={**gauss_audit, **grepair},
                    n_synthetic=len(anchors), nearest_neighbor={'synthetic_to_train_median':float(np.median(fake_nn)),
                    'train_to_other_train_median':float(np.median(real_nn)),
                    'near_exact_fraction_distance_lt_1e_6':float(np.mean(fake_nn<1e-6))})
                if phase=='inner':
                    val = values(*val_data, mapping, codecs[phase], device)
                    permutation = shuffle_within_groups(subjects(valid), y(valid), seed+40000)
                    checks['eye_validation'] = {
                        'real_eye_loss':validation_loss(model, val, seed+7000,16),
                        'shuffled_eye_loss':validation_loss(model, val, seed+7000,16,eye_permutation=permutation),
                        'n_eye_rows_changed':int(np.sum(permutation!=np.arange(len(permutation))))}
                np.savez_compressed(pool_path, fm=raw, gaussian=graw, anchor_indices=anchors,
                    anchor_ids=fit.index.to_numpy(str)[anchors], labels=y(fit)[anchors],
                    fit_ids=fit.index.to_numpy(str), columns=np.asarray(columns))
                write_json(dest/'generation.json', checks)
            else:
                checks = read_json(dest/'generation.json')
                assert checks['fit_ids']==fit.index.tolist()
            all_records.append(checks)
            print(f"TRAIN {plan['protocol']} {plan['participant_id']} {phase} seed={seed} epochs={epochs} seconds={info['seconds']:.1f}",flush=True)
            del model
    files = [p for p in root.rglob('*') if p.is_file() and p.name in
             ['generator.pt','pools.npz','generation.json','generator_preprocessing.joblib']]
    result = {'status':'complete', 'records':all_records, 'seconds':time.perf_counter()-started,
              'hashes':{str(p.relative_to(root)):sha256(p) for p in files}}
    write_json(done, result)
    return result


def evaluate_phase(plan, phase, config):
    root = directory(plan)/phase
    done = root/'classification_complete.json'
    if done.exists():
        result = read_json(done)
        for file, digest in result['hashes'].items(): assert sha256(root/file)==digest
        return result
    start = time.perf_counter()
    schema, six, three = load_data()
    data = six if plan['protocol']=='six_seconds_trial80' else three
    fit_ids = plan['inner_fit_ids'] if phase=='inner' else plan['train_ids']
    eval_ids = plan['validation_ids'] if phase=='inner' else plan['test_ids']
    fit, target = data.loc[fit_ids], data.loc[eval_ids]
    cols = schema['features']['fused']
    real = fit[cols].to_numpy(); labels = fit.class_id.to_numpy(int)
    test = target[cols].to_numpy(); truth = target.class_id.to_numpy(int)
    records = []; model_files = []
    root.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for name in MODELS:
            base = joblib.load(OLD/plan['protocol']/plan['participant_id']/'fused'/f'{name}.joblib')
            template = base['pipeline']
            preprocessing = clone(template[:-1]).fit(real,labels)
            real_z = preprocessing.transform(real); test_z = preprocessing.transform(test)
            estimator = clone(template[-1])
            if name=='rf': estimator.set_params(n_jobs=1)
            transformer_file = root/f'{name}_classifier_preprocessing.joblib'
            joblib.dump({'preprocessing':preprocessing,'fit_ids':fit_ids,'feature_columns':cols},transformer_file,compress=3)
            for arm in ['real']+config['arms']:
                for seed in ([0] if arm=='real' else config['seeds']):
                    if arm!='real':
                        with np.load(root/f'seed{seed}'/'pools.npz') as p:
                            anchors = p['anchor_indices']; synthetic_y = p['labels']
                            synthetic = real[anchors] if arm=='duplicate' else p[arm]
                        synthetic_z = preprocessing.transform(synthetic)
                    for ratio in ([0.] if arm=='real' else config['ratios']):
                        n = int(np.floor(len(real)*ratio+.5))
                        dest = root/'classifiers'/f'{name}_{arm}_seed{seed}_ratio{ratio:g}'
                        json_path = dest.with_suffix('.json')
                        # with_suffix would strip a decimal suffix: use literal concatenation.
                        json_path = Path(str(dest)+'.json')
                        model_path = Path(str(dest)+'.joblib')
                        if json_path.exists():
                            record = read_json(json_path)
                            if phase=='outer': assert sha256(model_path)==record['model_sha256']
                            records.append(record)
                            if phase=='outer': model_files.append(model_path)
                            continue
                        a = real_z if not n else np.concatenate([real_z,synthetic_z[:n]])
                        b = labels if not n else np.concatenate([labels,synthetic_y[:n]])
                        trained = clone(estimator).fit(a,b)
                        pred = trained.predict(test_z)
                        if arm=='real' and phase=='outer':
                            np.testing.assert_array_equal(pred,template.predict(test))
                        record = {'protocol':plan['protocol'], 'participant_id':plan['participant_id'],
                            'phase':phase, 'classifier':name, 'arm':arm, 'seed':seed, 'ratio':ratio,
                            'n_real':len(real), 'n_synthetic':n, 'n_total':len(a), 'fit_ids':fit_ids,
                            'evaluation_ids':eval_ids, 'evaluation_data':'real_only',
                            'y_true':truth.tolist(),'y_pred':pred.astype(int).tolist(),
                            'params':base['selected_params'], **metrics(truth,pred)}
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        if phase=='outer':
                            joblib.dump(trained,model_path,compress=3)
                            replay=joblib.load(model_path).predict(test_z)
                            np.testing.assert_array_equal(pred,replay)
                            record['model_sha256']=sha256(model_path)
                            record['model_file']=str(model_path.relative_to(root)); model_files.append(model_path)
                        write_json(json_path,record); records.append(record)
    hashes={str(p.relative_to(root)):sha256(p) for p in model_files}
    for p in root.glob('*_classifier_preprocessing.joblib'): hashes[str(p.relative_to(root))]=sha256(p)
    result={'status':'complete','protocol':plan['protocol'],'participant_id':plan['participant_id'],
            'phase':phase,'records':records,'seconds':time.perf_counter()-start,'hashes':hashes}
    write_json(done,result)
    return result


def summarize(plans, config):
    rows=[]; selected=[]
    for p in plans:
        root=directory(p)
        if not all((root/phase/'classification_complete.json').exists() for phase in ['inner','outer']): continue
        inner=pd.DataFrame(read_json(root/'inner/classification_complete.json')['records'])
        outer=pd.DataFrame(read_json(root/'outer/classification_complete.json')['records'])
        rows.extend(outer.to_dict('records'))
        for name in MODELS:
            for arm in config['arms']:
                candidates=inner[(inner.classifier==name)&inner.arm.isin(['real',arm])]
                means=candidates.groupby('ratio').balanced_accuracy.mean()
                best=sorted(means.index,key=lambda r:(-means.loc[r],r))[0]
                chosen=outer[(outer.classifier==name)&(outer.arm==('real' if best==0 else arm))&(outer.ratio==best)]
                selected.append({'protocol':p['protocol'],'participant_id':p['participant_id'],
                    'classifier':name,'arm':arm,'selected_ratio':float(best),
                    **{m:float(chosen[m].mean()) for m in ['accuracy','balanced_accuracy','macro_f1']}})
    if not rows: return
    df=pd.DataFrame(rows); summary=[]; selected_df=pd.DataFrame(selected)
    for key,g in df.groupby(['protocol','classifier','arm','ratio']):
        by_person=g.groupby('participant_id')[['accuracy','balanced_accuracy','macro_f1']].mean()
        row=dict(zip(['protocol','classifier','arm','ratio'],key));row['subjects']=len(by_person)
        for m in by_person:
            z=by_person[m].to_numpy(); rng=np.random.default_rng(42)
            row[m]=float(z.mean()); row[m+'_ci95']=np.quantile(rng.choice(z,(10000,len(z)),replace=True).mean(1),[.025,.975]).tolist()
        summary.append(row)
    status='complete' if df.groupby(['protocol','participant_id']).ngroups==len(plans) else 'partial'
    write_json(REPORT/'results.json',{'status':status,'summary':summary,'selected':selected,
                                    'outer_classifier_records':rows})
    pd.DataFrame(summary).to_csv(REPORT/'summary.tsv',sep='\t',index=False)
    df.drop(columns=['fit_ids','evaluation_ids','y_true','y_pred','confusion_matrix']).to_csv(REPORT/'per_seed.tsv',sep='\t',index=False)
    selected_df.to_csv(REPORT/'selected_ratios.tsv',sep='\t',index=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['prepare','train','evaluate','summarize','all'],default='all')
    parser.add_argument('--subject');parser.add_argument('--jobs',type=int,default=3)
    args=parser.parse_args()
    config=read_json(ROOT/'configs/within_medium_fm_v1.json')
    schema,six,three,plans=prepare(config)
    tasks=[p for p in plans if not args.subject or p['participant_id']==args.subject]
    if not tasks: raise ValueError('No matching subject')
    if not 1<=args.jobs<=4: raise ValueError('Use 1 to 4 CPU workers')
    if args.phase=='prepare': print('Prepared',len(plans),'isolated participant/segmentation plans',flush=True);return
    started=time.perf_counter()
    if args.phase in ['train','all']:
        import torch
        if not torch.cuda.is_available(): raise RuntimeError('Use the CUDA environment')
        torch.set_num_threads(1)
        for i,p in enumerate(tasks,1):
            with threadpool_limits(limits=1):
                train_plan(p,config,schema,six if p['protocol']=='six_seconds_trial80' else three,'cuda')
            print(f'GENERATION_DONE {i}/{len(tasks)}',flush=True)
    if args.phase in ['evaluate','all']:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures=[pool.submit(evaluate_phase,p,phase,config) for p in tasks for phase in ['inner','outer']]
            for i,f in enumerate(as_completed(futures),1):
                r=f.result();print(f"CLASSIFIERS_DONE {i}/{len(futures)} {r['protocol']} {r['participant_id']} {r['phase']} {r['seconds']:.1f}s",flush=True)
    if args.phase in ['summarize','evaluate','all']: summarize(plans,config)
    write_json(RUN/'last_invocation.json',{'phase':args.phase,'subject':args.subject,
        'finished_utc':datetime.now(timezone.utc).isoformat(),'seconds':time.perf_counter()-started})
    print('COMPLETE',args.phase,round(time.perf_counter()-started,1),'seconds',flush=True)


if __name__=='__main__': main()
