"""Protocol tests for nested augmentation; does not train a generator."""
import copy
import unittest
import numpy as np
import pandas as pd
from run_augmentation_sweep import nested_anchors, audit_partition, select_ratios, aggregate, RATIOS


class SweepTests(unittest.TestCase):
    def test_every_prefix_preserves_every_training_condition(self):
        subjects = np.array(['a', 'a', 'b', 'b', 'b', 'c', 'c'])
        labels = np.array([0, 1, 0, 1, 1, 1, 2])
        anchors = nested_anchors(len(labels), 11)
        for ratio in RATIOS:
            prefix = anchors[:ratio * len(labels)]
            np.testing.assert_array_equal(np.bincount(prefix), np.full(len(labels), ratio))
            for subject, label in set(zip(subjects, labels)):
                mask = (subjects == subject) & (labels == label)
                self.assertEqual(int(mask[prefix].sum()), ratio * int(mask.sum()))

    def test_determinism_and_seed_variation(self):
        np.testing.assert_array_equal(nested_anchors(23, 11), nested_anchors(23, 11))
        self.assertFalse(np.array_equal(nested_anchors(23, 11), nested_anchors(23, 22)))
        with self.assertRaises(ValueError):
            nested_anchors(0, 11)

    def make_fold(self):
        return {name: {'sample_ids': [f'row{i}' for i in inds], 'subjects': [f's{i}' for i in inds]}
                for name, inds in [('inner_train', range(9)), ('inner_validation', range(9, 11)),
                                   ('outer_train', range(11)), ('outer_test', [11])]}

    def test_inner_outer_roles_and_validation_refit(self):
        fold = self.make_fold()
        audit_partition(fold)
        self.assertTrue(set(fold['inner_validation']['subjects']) <= set(fold['outer_train']['subjects']))
        bad = copy.deepcopy(fold)
        bad['outer_train']['sample_ids'][0] = 'row11'
        with self.assertRaises(ValueError):
            audit_partition(bad)
        bad = copy.deepcopy(fold)
        bad['inner_validation']['subjects'][0] = 's0'
        with self.assertRaises(ValueError):
            audit_partition(bad)

    def records(self):
        return [{'model': 'svm_rbf', 'arm': 'real' if r == 0 else 'transformer', 'ratio': r,
                 'accuracy': .8, 'balanced_accuracy': .5, 'macro_f1': .4}
                for r in [0] + RATIOS]

    def test_real_only_can_win_and_ties_prefer_smaller_ratio(self):
        rows = self.records()
        self.assertEqual(select_ratios(rows, ['svm_rbf'])['svm_rbf']['selected_ratio'], 0)
        rows[0]['balanced_accuracy'] = .3
        self.assertEqual(select_ratios(rows, ['svm_rbf'])['svm_rbf']['selected_ratio'], 1)

    def test_selection_averages_seeds_not_best_seed(self):
        rows = self.records()
        rows[1]['balanced_accuracy'] = .99
        rows.append({**rows[1], 'balanced_accuracy': .0})
        rows[2]['balanced_accuracy'] = .6
        self.assertEqual(select_ratios(rows, ['svm_rbf'])['svm_rbf']['selected_ratio'], 2)

    def test_selection_uses_balanced_accuracy_before_accuracy(self):
        rows = self.records()
        rows[3].update(accuracy=.1, balanced_accuracy=.6)
        rows[4].update(accuracy=1., balanced_accuracy=.4)
        self.assertEqual(select_ratios(rows, ['svm_rbf'])['svm_rbf']['selected_ratio'], 3)

    def test_seeds_then_equal_person_mean(self):
        rows = []
        for person, scores in [('person_a', [.2, .3, .4]), ('person_b', [.6, .9, .9])]:
            for seed, score in zip([11, 22, 33], scores):
                rows.append({'fold_id': person, 'model': 'svm_rbf', 'seed': seed,
                    'accuracy': score, 'balanced_accuracy': score, 'macro_f1': score})
        metrics = ['accuracy', 'balanced_accuracy', 'macro_f1']
        people = pd.DataFrame(rows).groupby(['fold_id', 'model'], as_index=False)[metrics].mean()
        reported = aggregate(people, ['model']).iloc[0]
        self.assertEqual(reported.test_subjects, 2)
        self.assertAlmostEqual(reported.balanced_accuracy_mean, .55)


if __name__ == '__main__':
    unittest.main(verbosity=2)
