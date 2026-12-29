"""Numerical checks for the supplement's all-ID validation and paired estimation."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from foodlens.metrics import evaluate_records
from foodlens.schema import assemble
from scripts.supp_metrics import (bootstrap, circular_draws, contrasts, flatten,
                                  read_predictions, resample, seed_summary, sufficient_stats)


def record(*names):
    return assemble([dict(name=name, weight_g=10*(1+i)) for i,name in enumerate(names)],
                    [35,120,7,9,8])


class SupplementMetrics(unittest.TestCase):
    def test_draws_match_circular_reference(self):
        w = circular_draws(414)
        self.assertEqual(w.shape, (5001,414))
        self.assertTrue((w.sum(axis=1)==414).all())
        self.assertTrue((w[0]==1).all())
        rng = np.random.default_rng(42)
        for draw in range(1,6):
            expanded = [(start+i)%414 for start in rng.integers(0,414,size=42) for i in range(10)]
            np.testing.assert_array_equal(np.bincount(expanded[:414], minlength=414),w[draw])

    def test_expanded_corpus_and_failure_denominators(self):
        truth = dict(a=record('a','b','c'), b=record('d'), c=record('a'), d=record('e','f'))
        pred = {'c':dict(raw='invalid',truncated=True,status='inference_failed'),
                'a':dict(record=record('c','a','z'),failures=[{'weight_g':3}]),
                'd':dict(record=record())}
        row, stats = sufficient_stats(truth,pred)
        self.assertEqual(row['missing_predictions'],1)
        self.assertEqual(row['parse_failed'],2)
        self.assertEqual(row['inference_failed'],1)
        self.assertEqual(row['truncated'],1)
        self.assertEqual(row['empty_records'],1)
        self.assertEqual(row['samples'],4)
        self.assertNotEqual(row['name_micro_f1'],row['name_macro_f1'])
        repeats = ['a','a','b','d']
        actual = resample(stats, np.array([[1,1,1,1],[2,1,0,1]],dtype=float))
        expected = flatten(evaluate_records({str(i):truth[k] for i,k in enumerate(repeats)},
                                           {str(i):pred[k] for i,k in enumerate(repeats) if k in pred}))
        for k,v in actual.items():
            np.testing.assert_allclose(v,[row[k],expected[k]],atol=1e-12,err_msg=k)

    def test_no_matches_is_undefined_and_stays_in_table(self):
        target = {'a':record('a')}
        w = circular_draws(1,repeats=3)
        values, stats = sufficient_stats(target,{})
        self.assertIsNone(values['weight_matched_mae'])
        result = resample(stats,w)
        compared = bootstrap(dict(S1=result,S0=result))
        check = {k['metric']:k for k in compared}
        self.assertIsNone(check['weight_matched_mae']['lo95'])
        self.assertEqual(check['weight_union_mae']['value'],10)
        self.assertEqual(check['name_micro_f1']['value'],0)

    def test_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'test.json'
            path.write_text(json.dumps([{'id':'a'},{'id':'a'}]))
            with self.assertRaises(ValueError): read_predictions(path)
        with self.assertRaises(ValueError): sufficient_stats({'a':record('a')},{'b':{}})

    def test_comparisons_include_optional_and_matched_arms(self):
        arms = ['Enc_dual_mean', 'Enc_sig_mean', 'Enc_dual_123', 'Enc_sig_123',
                'V4_B4_D_div5', 'V4_B4_D', 'T6_3407', 'T1_3407',
                'V4_on2_avg', 'A4_visual', 'V3_on4_avg', 'A3_visual',
                'V4_on2_mean', 'V3_mean', 'V4_123', 'V3_on4_123',
                'Full_B5T4_mean','Full_B3','V4_B5T4_3407','V4_B5']
        selected = contrasts(arms)
        for a,b in zip(arms[::2],arms[1::2],strict=True):
            self.assertIn((a,b),selected)

    def test_seed_mean_is_paired_not_pooled(self):
        rows,reps = {},{}
        for seed,value in zip((42,2027,3407),(.1,.2,.3),strict=True):
            for g,shift in [('T1',0.),('T4',.2)]:
                k = f'{g}_{seed}'
                rows[k] = dict(arm=k,name_micro_f1=value+shift)
                reps[k] = {'name_micro_f1':np.array([value,value-.01,value+.05])+shift}
        summary = seed_summary(rows,reps)
        self.assertAlmostEqual(summary[0]['std'],.1)
        self.assertAlmostEqual(summary[0]['mean'],.2)
        self.assertTrue(('T4_mean','T1_mean') in contrasts(reps))
        for row in bootstrap(reps):
            np.testing.assert_allclose([row['delta'],row['lo95'],row['hi95']],[.2,.2,.2])


if __name__ == '__main__':
    unittest.main()
