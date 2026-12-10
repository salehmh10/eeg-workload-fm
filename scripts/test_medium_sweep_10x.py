"""Pool-extension provenance checks; no real generator sampling or ML fitting."""
import unittest
from unittest.mock import patch
import tempfile
import json
from pathlib import Path
import numpy as np
import pandas as pd
import run_medium_sweep_10x as sweep


class IdentityPreprocessor:
    def transform(self, frame):
        return frame.to_numpy()


class RatioStub:
    def ratio_audit(self, x):
        return {'ratio_max_relative_error': 0.}


class SweepChecks(unittest.TestCase):
    def fixture(self):
        n = 7
        columns = [f'f{i}' for i in range(175)]
        values = np.arange(n*175, dtype=float).reshape(n, 175)
        values[1, 160] = np.nan
        fit = pd.DataFrame(values, columns=columns, index=[f'train{i}' for i in range(n)])
        fit['class_id'] = np.arange(n) % 3
        old_a = np.tile(np.arange(n), 3)
        new_a = np.concatenate([old_a, sweep.extension_anchors(n, 123)])
        def pool(a):
            return {'fm': values[a].copy(), 'gaussian': values[a].copy(),
                    'anchor_indices': a, 'anchor_ids': fit.index.to_numpy()[a],
                    'labels': fit.class_id.to_numpy()[a], 'fit_ids': fit.index.to_numpy(),
                    'columns': np.asarray(columns)}
        return pool(new_a), pool(old_a), fit, ['heldout1'], columns, IdentityPreprocessor(), RatioStub(), 10

    def test_balanced_blocks_and_determinism(self):
        for n in [7, 31, 38, 47, 144]:
            result = sweep.extension_anchors(n, 50011)
            np.testing.assert_array_equal(result, sweep.extension_anchors(n, 50011))
            self.assertEqual(len(result), 7*n)
            np.testing.assert_array_equal(np.bincount(result, minlength=n), np.full(n, 7))
            for block in range(7):
                np.testing.assert_array_equal(np.sort(result[block*n:(block+1)*n]), np.arange(n))

    def test_prefix_eye_and_split_provenance(self):
        args = self.fixture()
        self.assertEqual(sweep.check_pool(*args)['status'], 'PASS')
        args[0]['fm'][0, 0] += 1
        with self.assertRaises(AssertionError):
            sweep.check_pool(*args)
        args = self.fixture()
        args[0]['fm'][-1, 154] += 1
        with self.assertRaises(AssertionError):
            sweep.check_pool(*args)
        args = list(self.fixture())
        args[3] = ['train0']
        with self.assertRaises(AssertionError):
            sweep.check_pool(*args)

    def test_frozen_evaluator_loads_without_torch(self):
        import sys
        # A source-hash fixture is enough for import/provenance testing; no
        # participant data, fitted parent run or classifier execution is needed.
        source = sweep.ROOT / 'scripts/run_within_medium_fm.py'
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            (parent / 'frozen_manifest.json').write_text(json.dumps({
                'hashes': {str(source): sweep.sha256(source)}}), encoding='utf-8')
            with patch.object(sweep, 'PARENT', parent):
                ns = sweep.light_namespace()
        self.assertEqual(ns['RUN'], sweep.RUN)
        self.assertNotIn('torch', sys.modules)
        self.assertEqual(ns['evaluate_phase'].__globals__['RUN'], sweep.RUN)


if __name__ == '__main__':
    unittest.main()
