"""Regression checks for isolation, nested counts and codec/medium-network contract."""
import unittest
import numpy as np
import torch
from run_within_medium_fm import (ROOT, read_json, load_data, prepare, FoldPreprocessor,
                                FeatureCodec, nested_anchors)
from feature_flow import FeatureFlow
from conditional_transformer_flow import generate_features


class MediumChecks(unittest.TestCase):
    def test_counts(self):
        for n in [31,38,47,48,101]:
            y=np.arange(n)%3;s=np.array(['s']*n)
            a=nested_anchors(s,y,11)
            self.assertEqual(len(a),3*n)
            np.testing.assert_array_equal(np.bincount(a,minlength=n),np.full(n,3))
            for k in range(3): self.assertEqual(len(set(a[k*n:(k+1)*n])),n)
            half=int(np.floor(n*.5+.5))
            self.assertTrue(np.all(np.abs(np.bincount(y[a[:half]],minlength=3)-np.bincount(y,minlength=3)*half/n)<=1))

    def test_partition_and_medium_contract(self):
        config=read_json(ROOT/'configs/within_medium_fm_v1.json')
        schema,six,three,plans=prepare(config)
        self.assertEqual(len(plans),24)
        for p in plans:
            self.assertFalse(set(p['train_ids'])&set(p['test_ids']))
            self.assertFalse(set(p['inner_fit_ids'])&set(p['validation_ids']))
            self.assertFalse(p['inner_audit']['shared_trial_count'])
        p=plans[0]; frame=six.loc[p['inner_fit_ids']]
        pre=FoldPreprocessor(schema['features']['fused'],schema['log_before_standardization']).fit(frame)
        x=pre.transform(frame);codec=FeatureCodec(schema,pre,x)
        model=FeatureFlow(1,config).eval()
        count=sum(p.numel() for p in model.parameters())
        self.assertGreater(count,376121);self.assertLess(count,3934081)
        out,check=generate_features(model,{'sub-001':1},x,frame.class_id.to_numpy(),
            frame.participant_id.to_numpy(),np.array([0,1,2]),codec,11,steps=2)
        np.testing.assert_array_equal(out[:,153:],x[:3,153:])
        self.assertLess(check['ratio_max_relative_error'],1e-10)
        print('Medium parameter count:',count)


if __name__=='__main__': unittest.main()
