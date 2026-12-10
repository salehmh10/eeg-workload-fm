"""Independently replay within-person predictions and audit all split manifests."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from run_within_subject import (ROOT,RUN,REPORT,read_json,load_data,partition_audit,
                               metrics,MODELS,METRICS,sha256,write_json)


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    manifest=read_json(RUN/'run_manifest.json')
    assert manifest['status']=='complete'
    for name,digest in manifest['config']['hashes'].items(): assert sha256(Path(name))==digest,name
    schema,six,three=load_data();plans=read_json(RUN/'splits.json')
    assert len(plans)==36
    checks={'status':'PASS','splits':len(plans),'outer_models_replayed':0,'inner_fits_checked':0,
            'real_evaluation_only':True,'generator_used':False,'ecg_predictors':0,
            'strict_protocol_shared_trials':0,'paper_overlap_test_windows_with_train_overlap':0,
            'paper_overlap_test_windows':0}
    rows=[]
    for plan in plans:
        frame=six if plan['protocol']=='six_seconds_trial80' else three
        train,test=frame.loc[plan['train_ids']],frame.loc[plan['test_ids']]
        check=partition_audit(train,test);assert check==plan['audit']
        strict=plan['protocol']!='overlap3_seconds_window80_paper'
        if strict:
            assert check['shared_trial_count']==0 and check['test_windows_overlapping_train_time_count']==0
        else:
            checks['paper_overlap_test_windows_with_train_overlap']+=check['test_windows_overlapping_train_time_count']
            checks['paper_overlap_test_windows']+=len(test)
        if plan['protocol']=='overlap3_seconds_trial80':
            six_plan=next(p for p in plans if p['participant_id']==plan['participant_id'] and p['protocol']=='six_seconds_trial80')
            assert set(train.parent_sample_id)<=set(six_plan['train_ids'])
            assert set(test.parent_sample_id)<=set(six_plan['test_ids'])
        for modality in ['fused','eeg']:
            directory=RUN/plan['protocol']/plan['participant_id']/modality
            result=read_json(directory/'results.json');assert result['status']=='complete'
            assert sorted(r['model'] for r in result['records'])==sorted(MODELS)
            for record in result['records']:
                assert record['test_ids']==test.index.tolist()
                assert record['evaluation_data']=='real_only'
                assert record['y_true']==test.class_id.tolist()
                saved=joblib.load(directory/record['model_file'])
                assert sha256(directory/record['model_file'])==record['model_sha256']
                assert saved['fit_ids']==train.index.tolist()
                cols=saved['feature_columns'];assert cols==schema['features'][modality]
                assert not set(cols)&set(schema['eye_quality_excluded_from_models'])
                assert not any(c.startswith('ecg_') for c in cols)
                pred=saved['pipeline'].predict(test[cols].to_numpy())
                np.testing.assert_array_equal(pred,record['y_pred'])
                np.testing.assert_allclose(saved['pipeline'].named_steps['imputer'].statistics_,np.nanmedian(train[cols].to_numpy(),axis=0))
                score=metrics(test.class_id.to_numpy(),pred)
                for k in METRICS: assert abs(score[k]-record[k])<1e-12
                selection=read_json(directory/(record['model']+'_selection_frozen.json'))
                candidates=selection['candidates'];best=max(range(len(candidates)),key=lambda i:candidates[i]['inner_balanced_accuracy'])
                assert selection['selected_index']==best
                assert candidates[best]['params']==record['params']==saved['selected_params']
                for candidate in candidates:
                    seen=[]
                    for fold in candidate['folds']:
                        a,b=fold['fit_ids'],fold['validation_ids']
                        assert not (set(a+b)&set(test.index))
                        assert set(a)|set(b)==set(train.index)
                        check_inner=partition_audit(train.loc[a],train.loc[b]);assert check_inner==fold['audit']
                        if strict: assert check_inner['shared_trial_count']==0
                        cm=np.asarray(fold['confusion_matrix']);ba=np.mean(np.diag(cm)/cm.sum(1))
                        assert abs(ba-fold['balanced_accuracy'])<1e-12
                        seen.extend(b);checks['inner_fits_checked']+=1
                    assert len(seen)==len(set(seen))==len(train)
                    assert abs(np.mean([f['balanced_accuracy'] for f in candidate['folds']])-candidate['inner_balanced_accuracy'])<1e-12
                rows.append(record);checks['outer_models_replayed']+=1
    assert checks['outer_models_replayed']==216
    calculated=pd.DataFrame(rows).groupby(['protocol','modality','model'])[METRICS].mean().sort_index()
    summary=pd.DataFrame(read_json(REPORT/'results_summary.json')['summary']).set_index(['protocol','modality','model']).sort_index()
    np.testing.assert_allclose(calculated,summary[[m+'_mean' for m in METRICS]],atol=1e-12)
    write_json(REPORT/'independent_validation.json',checks)
    print(json.dumps(checks,indent=2))


if __name__=='__main__':
    main()
