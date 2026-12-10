"""Run stages 6-7 on frozen nested LOSO splits; no neural model is trained."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from classic_experiments import (choose_classifier,classifier,matching_anchors,ConditionalGaussian,
                                 subject_mean_metrics,predict_with_metadata)
from fold_preprocessing import FoldPreprocessor
from prepare_reference_pipeline import sha256,write_json
from finalize_stages_3_5 import validate_splits

RUN=ROOT/'artifacts/stages_6_7_v1'
REPORT=ROOT/'reports/stages_6_7'


def load_inputs():
    config=json.loads((ROOT/'configs/stages_6_7_v1.json').read_text(encoding='utf-8'))
    schema=json.loads((ROOT/'data/processed/feature_schema_v1.json').read_text(encoding='utf-8'))
    splits=json.loads((ROOT/'data/splits/nested_loso_v1.json').read_text(encoding='utf-8'))
    path=ROOT/schema['dataset_path']
    assert sha256(path)==schema['dataset_sha256']==splits['dataset_sha256']
    data=pd.read_csv(path,sep='\t').copy()
    validate_splits(data,splits)
    return config,schema,splits,data.set_index('sample_id',drop=False)


def predict_rows(frame,prediction,fold,model,modality,arm,ratio,seed):
    return [{'fold_id':fold,'model':model,'modality':modality,'arm':arm,'ratio':ratio,'seed':seed,
             'sample_id':sample,'participant_id':subject,'y_true':int(actual),'y_pred':int(pred)}
            for sample,subject,actual,pred in zip(frame.sample_id,frame.participant_id,frame.class_id,prediction)]


def process_fold(fold_index):
    config,schema,splits,data=load_inputs()
    fold=splits['folds'][fold_index];fold_id=fold['fold_id']
    directory=RUN/fold_id;directory.mkdir(parents=True,exist_ok=True)
    completed=directory/'results.json'
    if completed.exists():
        existing=json.loads(completed.read_text())
        if existing.get('status')=='complete': return {'fold_id':fold_id,'resumed':True,'seconds':existing['seconds']}
    started=time.perf_counter()
    result={'fold_id':fold_id,'status':'running','baseline':[],'augmentation':[],
            'ratio_selections':[],'augmentation_audit':[],'fit_audit':[]}
    write_json(directory/'progress.json',{'status':'baseline','fold_id':fold_id})
    predictions=[];history=[]
    inner=data.loc[fold['inner_train']['sample_ids']]
    validation=data.loc[fold['inner_validation']['sample_ids']]
    outer=data.loc[fold['outer_train']['sample_ids']]
    test=data.loc[fold['outer_test']['sample_ids']]
    y_inner=inner.class_id.to_numpy(int);y_outer=outer.class_id.to_numpy(int)
    y_validation=validation.class_id.to_numpy(int)
    selected={};fused_cache=None
    with threadpool_limits(limits=config['native_threads_per_worker']):
        for modality in config['baseline_modalities']:
            columns=schema['features'][modality]
            log=[c for c in schema['log_before_standardization'] if c in columns]
            pre_inner=FoldPreprocessor(columns,log).fit(inner)
            xi=pre_inner.transform(inner);xv=pre_inner.transform(validation)
            pre_outer=FoldPreprocessor(columns,log).fit(outer)
            xo=pre_outer.transform(outer);xt=pre_outer.transform(test)
            result['fit_audit'].extend([
                {'kind':'transform','modality':modality,'phase':'inner','fit_ids':inner.sample_id.tolist(),'n_samples':len(inner)},
                {'kind':'transform','modality':modality,'phase':'outer','fit_ids':outer.sample_id.tolist(),'n_samples':len(outer)}])
            if modality=='fused': fused_cache=(pre_inner,pre_outer,xi,xv,xo,xt)
            for model in config['models']:
                params,search=choose_classifier(model,xi,y_inner,xv,y_validation,validation.participant_id.to_numpy(),config)
                selected[(modality,model)]=params
                for record in search: history.append({'fold_id':fold_id,'modality':modality,'model':model,**record})
                fitted=classifier(model,params,config).fit(xo,y_outer)
                prediction,score,matrix=predict_with_metadata(fitted,xt,test)
                result['baseline'].append({'modality':modality,'model':model,'arm':'real','ratio':0.,'seed':config['classifier_seed'],
                                           'params':params,'n_real_train':len(outer),**score,'confusion_matrix':matrix})
                predictions.extend(predict_rows(test,prediction,fold_id,model,modality,'real',0.,config['classifier_seed']))
                if config['save_baseline_models']:
                    joblib.dump({'preprocessor':pre_outer,'classifier':fitted,'feature_columns':columns,
                                 'fit_sample_ids':outer.sample_id.tolist(),'params':params,
                                 'classes':schema['classes'],'dataset_sha256':schema['dataset_sha256']},
                                directory/f'baseline_{modality}_{model}.joblib',compress=3)
        if fused_cache is None: raise ValueError('A fused baseline is required before augmentation.')
        pre_inner,pre_outer,xi,xv,xo,xt=fused_cache
        joblib.dump({'inner':pre_inner,'outer':pre_outer},directory/'fused_preprocessors.joblib',compress=3)
        write_json(directory/'progress.json',{'status':'augmentation','fold_id':fold_id})
        inner_scores=[]
        # The inner phase is completed and ratios are chosen before any outer
        # augmented model is trained or evaluated.
        for phase,frame,x,y,eval_frame,x_eval in [
                ('inner',inner,xi,y_inner,validation,xv),('outer',outer,xo,y_outer,test,xt)]:
            subjects=frame.participant_id.to_numpy()
            samplers={name:ConditionalGaussian(len(schema['features']['eeg']),condition_eye=(name=='gaussian_class_subject_eye')).fit(x,subjects,y)
                      for name in config['augmentation_arms'] if name.startswith('gaussian')}
            result['fit_audit'].append({'kind':'gaussian_and_bounds','phase':phase,'fit_ids':frame.sample_id.tolist(),
                                        'groups':int(len(next(iter(samplers.values())).groups_)),
                                        'minimum_group_size':min(g['n'] for g in next(iter(samplers.values())).groups_.values())})
            for ratio in config['augmentation_ratios']:
                for seed in config['augmentation_seeds']:
                    anchors=matching_anchors(subjects,y,ratio,seed)
                    anchor_ids=frame.sample_id.to_numpy()[anchors]
                    assert set(anchor_ids).issubset(frame.sample_id)
                    assert set(anchor_ids).isdisjoint(eval_frame.sample_id)
                    augmented_y=np.concatenate([y,y[anchors]])
                    for arm in config['augmentation_arms']:
                        if arm=='duplicate':
                            generated=x[anchors].copy();diagnostic={'clipped_fraction':0.}
                        else:
                            generated,diagnostic=samplers[arm].generate(x,subjects,y,anchors,seed+100000)
                        np.testing.assert_array_equal(generated[:,153:],x[anchors,153:])
                        augmented_x=np.concatenate([x,generated],axis=0)
                        audit={'phase':phase,'arm':arm,'ratio':ratio,'seed':seed,'n_real':len(x),'n_added':len(anchors),
                               'actual_ratio':len(anchors)/len(x),'anchor_ids':anchor_ids.tolist(),
                               'synthetic_class_counts':{str(c):int((y[anchors]==c).sum()) for c in [0,1,2]},**diagnostic}
                        result['augmentation_audit'].append(audit)
                        if phase=='outer' and config['save_outer_augmentation_features']:
                            output=directory/'augmentation';output.mkdir(exist_ok=True)
                            np.savez_compressed(output/f'{arm}_ratio{int(ratio*100)}_seed{seed}.npz',
                                X_generated=generated,y_generated=y[anchors],anchor_ids=np.asarray(anchor_ids,dtype=str),
                                feature_columns=np.asarray(schema['features']['fused'],dtype=str),
                                preprocessing_phase=np.array('outer real-only log/z-score'),
                                condition_subjects=np.asarray(subjects[anchors],dtype=str))
                        for model in config['models']:
                            params=selected[('fused',model)]
                            fitted=classifier(model,params,config).fit(augmented_x,augmented_y)
                            prediction=fitted.predict(x_eval).astype(int)
                            if phase=='inner':
                                score=subject_mean_metrics(y_validation,prediction,validation.participant_id.to_numpy())
                                inner_scores.append({'model':model,'arm':arm,'ratio':ratio,'seed':seed,**score})
                            else:
                                _,score,matrix=predict_with_metadata(fitted,x_eval,eval_frame)
                                result['augmentation'].append({'modality':'fused','model':model,'arm':arm,'ratio':ratio,'seed':seed,
                                    'n_real_train':len(x),'n_added':len(anchors),'params':params,**score,'confusion_matrix':matrix})
                                predictions.extend(predict_rows(test,prediction,fold_id,model,'fused',arm,ratio,seed))
            if phase=='inner':
                scores=pd.DataFrame(inner_scores)
                for model in config['models']:
                    for arm in config['augmentation_arms']:
                        subset=scores[(scores.model==model)&(scores.arm==arm)]
                        means=subset.groupby('ratio')[['balanced_accuracy','macro_f1']].mean().reset_index()
                        means=means.sort_values(['balanced_accuracy','macro_f1','ratio'],ascending=[False,False,True])
                        best=means.iloc[0]
                        result['ratio_selections'].append({'model':model,'arm':arm,'selected_ratio':float(best.ratio),
                            'selected_inner_balanced_accuracy':float(best.balanced_accuracy),'candidates':means.to_dict(orient='records')})
                write_json(directory/'inner_selection_frozen.json',{'classifier_params':{f'{k[0]}/{k[1]}':v for k,v in selected.items()},
                                                                   'ratios':result['ratio_selections']})
        result['inner_augmentation_scores']=inner_scores
    result['seconds']=time.perf_counter()-started
    prediction_path=directory/'test_predictions.tsv'
    pd.DataFrame(predictions).to_csv(prediction_path,sep='\t',index=False,lineterminator='\n')
    write_json(directory/'classifier_search.json',history)
    result['predictions_sha256']=sha256(prediction_path)
    result['status']='complete'
    write_json(completed,result)
    write_json(directory/'progress.json',{'status':'complete','seconds':result['seconds']})
    return {'fold_id':fold_id,'seconds':round(result['seconds'],2),'baseline_models':len(result['baseline']),
            'augmented_models':len(result['augmentation'])}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int);args=parser.parse_args()
    config,schema,splits,_=load_inputs()
    RUN.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    paths=[ROOT/'configs/stages_6_7_v1.json',Path(__file__),ROOT/'src/classic_experiments.py',ROOT/'src/fold_preprocessing.py',
           ROOT/'data/processed/feature_schema_v1.json',ROOT/'data/splits/nested_loso_v1.json']
    signature={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    manifest_path=RUN/'run_manifest.json'
    if manifest_path.exists():
        old=json.loads(manifest_path.read_text())
        if old['input_and_implementation_sha256']!=signature:
            raise RuntimeError('Inputs or implementation changed; create a versioned run rather than mixing results.')
    manifest={'started_utc':datetime.now(timezone.utc).isoformat(),'status':'running','configuration':config,
              'dataset_sha256':schema['dataset_sha256'],'input_and_implementation_sha256':signature,
              'python':sys.version,'packages':{n:importlib.metadata.version(n) for n in ['numpy','scipy','pandas','scikit-learn','joblib']},
              'completed_folds':[],'failed_folds':[],'training_scope':'Classical classifiers and statistical Gaussian only; no flow/diffusion training'}
    write_json(manifest_path,manifest)
    started=time.perf_counter();workers=args.workers or config['workers']
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    print(f'START {len(splits["folds"])} LOSO folds, {workers} workers; frozen input {schema["dataset_sha256"][:12]}',flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(process_fold,i):i for i in range(len(splits['folds']))}
        for future in as_completed(futures):
            index=futures[future]
            try:
                record=future.result();manifest['completed_folds'].append(record)
                print('COMPLETE',len(manifest['completed_folds']),json.dumps(record),flush=True)
            except Exception as exc:
                record={'fold':splits['folds'][index]['fold_id'],'error':repr(exc)}
                manifest['failed_folds'].append(record)
                print('FAILED',json.dumps(record),flush=True)
            manifest['wall_seconds']=time.perf_counter()-started
            write_json(manifest_path,manifest)
    manifest['status']='complete' if not manifest['failed_folds'] else 'failed'
    manifest['finished_utc']=datetime.now(timezone.utc).isoformat()
    manifest['wall_seconds']=time.perf_counter()-started
    write_json(manifest_path,manifest)
    print('FINISHED',manifest['status'],'wall_seconds',round(manifest['wall_seconds'],2),flush=True)
    if manifest['failed_folds']: raise SystemExit(1)


if __name__=='__main__':
    main()
