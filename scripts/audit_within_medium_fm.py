"""Independent readback of frozen inputs, split provenance, pools and predictions."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import torch
from threadpoolctl import threadpool_limits
from run_within_medium_fm import ROOT, RUN, REPORT, read_json, write_json, sha256
from run_within_subject import load_data, partition_audit
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def audit_plan(plan):
    schema,six,three=load_data()
    frame=six if plan['protocol']=='six_seconds_trial80' else three
    root=RUN/plan['protocol']/plan['participant_id']
    columns=schema['features']['fused']
    assert len(columns)==175 and not any(c.startswith('ecg_') for c in columns)
    counts={'pools':0,'neural_fits':0,'outer_models_replayed':0,'inner_score_records':0,
            'fm_outer_rows_across_seeds':0,'max_ratio_error':0.,'exact_eye_matches':True}
    for phase in ['inner','outer']:
        fit_ids=plan['inner_fit_ids'] if phase=='inner' else plan['train_ids']
        eval_ids=plan['validation_ids'] if phase=='inner' else plan['test_ids']
        fit,valid=frame.loc[fit_ids],frame.loc[eval_ids]
        check=partition_audit(fit,valid)
        assert check['shared_trial_count']==check['test_windows_overlapping_train_time_count']==0
        saved=joblib.load(root/phase/'generator_preprocessing.joblib')
        assert saved['fit_ids']==fit_ids and saved['preprocessor'].n_samples_seen_==len(fit)
        pre=saved['preprocessor'];codec=saved['codec']
        # Recompute fitting means using a fresh transform to expose accidental global fitting.
        from fold_preprocessing import FoldPreprocessor
        fresh=FoldPreprocessor(columns,schema['log_before_standardization']).fit(fit)
        np.testing.assert_array_equal(pre.mean_,fresh.mean_)
        for seed in [11,22,33]:
            dest=root/phase/f'seed{seed}'
            record=read_json(dest/'generation.json')
            assert record['fit_ids']==fit_ids and record['test_ids']==plan['test_ids']
            assert set(record['fit_ids']).isdisjoint(plan['test_ids'])
            checkpoint=torch.load(dest/'generator.pt',map_location='cpu',weights_only=False)
            assert checkpoint['status']=='complete' and checkpoint['info']['parameter_count']==1123242
            assert checkpoint['subject_mapping']=={plan['participant_id']:1}
            from conditional_transformer_flow import warmup_decay
            # Epoch rows log the LAST minibatch; 3s sets may have >1 batch.
            first=checkpoint['info']['history'][0]
            assert first['ema_decay']==warmup_decay(first['optimizer_steps'],.999)
            assert warmup_decay(1,.999)==0.
            assert all(torch.isfinite(v).all() for v in checkpoint['state_dict'].values())
            assert checkpoint['info']['n_fit']==len(fit)
            if phase=='outer':
                inner=read_json(root/'inner'/f'seed{seed}'/'generation.json')
                assert checkpoint['info']['selected_epochs']==inner['training']['selected_epochs']
            with np.load(dest/'pools.npz') as pool:
                assert pool['fit_ids'].tolist()==fit_ids
                assert pool['columns'].tolist()==columns
                a=pool['anchor_indices'];n=len(fit)
                assert len(a)==3*n
                np.testing.assert_array_equal(np.bincount(a,minlength=n),np.full(n,3))
                for block in range(3): assert len(set(a[block*n:(block+1)*n]))==n
                np.testing.assert_array_equal(pool['anchor_ids'],np.asarray(fit_ids)[a])
                np.testing.assert_array_equal(pool['labels'],fit.class_id.to_numpy()[a])
                assert set(pool['anchor_ids']).isdisjoint(eval_ids)
                for arm in ['fm','gaussian']:
                    raw=pool[arm]
                    assert raw.shape==(3*n,175)
                    np.testing.assert_array_equal(raw[:,153:],fit[columns].to_numpy()[a,153:])
                    assert np.isfinite(raw[:,:153]).all()
                    z=pre.transform(pd.DataFrame(raw,columns=columns))
                    error=codec.ratio_audit(z)['ratio_max_relative_error']
                    assert error<1e-9
                    counts['max_ratio_error']=max(counts['max_ratio_error'],error)
                for ratio in [.5,1,2,3]:
                    k=int(np.floor(n*ratio+.5))
                    assert len(a[:k])==k
            counts['pools']+=1;counts['neural_fits']+=1
            if phase=='outer': counts['fm_outer_rows_across_seeds']+=3*len(fit)
        result=read_json(root/phase/'classification_complete.json')
        assert len(result['records'])==111
        for filename,digest in result['hashes'].items(): assert sha256(root/phase/filename)==digest
        for r in result['records']:
            assert r['fit_ids']==fit_ids and r['evaluation_ids']==eval_ids
            assert r['evaluation_data']=='real_only'
            assert r['n_synthetic']==int(np.floor(len(fit)*r['ratio']+.5))
            assert r['n_total']==len(fit)+r['n_synthetic']
            truth=valid.class_id.to_numpy(int)
            np.testing.assert_array_equal(truth,r['y_true'])
            if phase=='outer':
                transform=joblib.load(root/phase/f"{r['classifier']}_classifier_preprocessing.joblib")
                assert transform['fit_ids']==fit_ids
                z=transform['preprocessing'].transform(valid[columns].to_numpy())
                model=joblib.load(root/phase/r['model_file'])
                pred=model.predict(z)
                np.testing.assert_array_equal(pred,r['y_pred'])
                counts['outer_models_replayed']+=1
            else:
                pred=np.asarray(r['y_pred']);counts['inner_score_records']+=1
            actual=[accuracy_score(truth,pred),balanced_accuracy_score(truth,pred),
                    f1_score(truth,pred,labels=[0,1,2],average='macro',zero_division=0)]
            np.testing.assert_allclose(actual,[r[k] for k in ['accuracy','balanced_accuracy','macro_f1']],atol=1e-14)
    return {'protocol':plan['protocol'],'participant_id':plan['participant_id'],**counts}


def limited_audit(plan):
    with threadpool_limits(limits=1): return audit_plan(plan)


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    frozen=read_json(RUN/'frozen_manifest.json')
    for path,digest in frozen['hashes'].items(): assert sha256(Path(path))==digest,path
    baseline=read_json(ROOT/'artifacts/within_subject_v1/run_manifest.json')
    # Also verify the archived QuantileClipper/paper model implementation used
    # when the reference estimators were originally created.
    for path,digest in baseline['config']['hashes'].items(): assert sha256(Path(path))==digest,path
    with ProcessPoolExecutor(max_workers=2) as workers:
        rows=list(workers.map(limited_audit,frozen['plans']))
    out={'status':'PASS','input_hashes_verified':len(frozen['hashes']),
         'original_baseline_source_hashes_verified':len(baseline['config']['hashes']),
         'participant_protocols':len(rows),'details':rows,
         'generator_fits':sum(r['neural_fits'] for r in rows),
         'pools_verified':sum(r['pools'] for r in rows),
         'outer_models_replayed':sum(r['outer_models_replayed'] for r in rows),
         'inner_score_records_verified':sum(r['inner_score_records'] for r in rows),
         'fm_outer_rows_across_seeds':sum(r['fm_outer_rows_across_seeds'] for r in rows),
         'limitation':'Fixed upstream subject calibration retained. Existing outer test cohort was previously examined; this is exploratory.',
         'audit_source_sha256':sha256(Path(__file__))}
    write_json(REPORT/'independent_audit.json',out)
    print(json.dumps({k:v for k,v in out.items() if k!='details'},indent=2),flush=True)


if __name__=='__main__': main()
