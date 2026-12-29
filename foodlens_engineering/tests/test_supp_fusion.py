"""Validation-only ablation policy checks, no historical data or accelerator needed."""
from itertools import combinations
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from scripts.supp_fusion_match import restore_features, replay_checkpoint, init_digest
from scripts.loop_meal import fit, normalize
from foodlens.schema import assemble
from scripts.supp_fusion import B_GROUPS, COMBINATIONS, policy, predict, weights
from scripts.loop_records import mix


class FusionTests(unittest.TestCase):
    cfg = dict(vote=.08, portion=.20, threshold=.18, minimum=.75, shrink=.45)
    names = ['apple', 'tomato']
    ids = ['x']

    @staticmethod
    def array(a,b):
        return dict(presence=np.array([[a,b]]), mass=np.array([[100., 120.]]),
                    totals=np.ones((1,5)),count=np.array([1.]))

    @staticmethod
    def source():
        return {'x': dict(record=assemble([dict(name='apple',weight_g=50.)],[1.]*5))}

    def test_powerset_and_renormalization(self):
        all_sets = {''.join(x) for i in range(1,5) for x in combinations('1234',i)}
        self.assertEqual(all_sets,set(COMBINATIONS))
        self.assertEqual(len(COMBINATIONS),15)
        np.testing.assert_allclose(weights('34',[.15,.15,.3,.4]),[0,0,3/7,4/7])
        self.assertEqual(len(B_GROUPS),12)
        for n in ['','111','9']:
            with self.assertRaises(ValueError):
                weights(n,[.15,.15,.3,.4])

    def test_disabled_is_exactly_visual(self):
        rule = policy(self.cfg,'',False)
        self.assertEqual((rule['vote'],rule['portion']),(0.,0.))
        pred = predict(self.names,self.array(.181,.1),self.ids,[],rule,True)
        self.assertEqual(pred[0]['record']['items'],[dict(name='apple',weight_g=63.1)])
        with self.assertRaises(ValueError):
            predict(self.names,self.array(.181,.1),self.ids,[],dict(rule,vote=.08),True)

    def test_threshold_only_allows_empty_and_retains_id(self):
        pred = predict(self.names,self.array(.17,.12),self.ids,[],policy(self.cfg,'',False),True)
        self.assertEqual(pred[0]['record']['items'],[])
        self.assertEqual(pred[0]['id'],'x')

    def test_count_ignores_removed_models(self):
        old,removed = self.array(.4,.1), self.array(.4,.1)
        old.pop('count')
        removed['count'] = np.array([200.])
        merged = mix([old,removed],[1.,0.])
        self.assertNotIn('count',merged)
        pred = predict(self.names,merged,self.ids,[],policy(self.cfg,''))
        self.assertEqual(len(pred[0]['record']['items']),1)

    def test_vote_and_median_are_separable(self):
        def mass(vote,portion):
            rule = policy(self.cfg,'H',vote=vote,portion=portion)
            rows = predict(self.names,self.array(.5,.02),self.ids,[self.source()],rule)
            return rows[0]['record']['items'][0]['weight_g']
        self.assertEqual(mass(False,False),77.5)
        self.assertEqual(mass(True,False),79.3)
        self.assertEqual(mass(False,True),69.8)
        self.assertEqual(mass(True,True),71.4)

    def test_masked_checkpoint_needs_no_dino(self):
        sig = (torch.full((2,4,3),5.),torch.full((2,4,64,3),4.))
        state = dict(config=dict(zero_standardized_prefix=[2,1]),
                     feature_stats=[(torch.ones(n),torch.full((n,),2.)) for n in (5,4)])
        x,g = restore_features(state,{'siglip2':sig},'cpu')
        self.assertEqual((x.shape[-1],g.shape[-1]),(5,4))
        self.assertTrue(torch.all(x[..., :2]==0))
        self.assertTrue(torch.all(g[..., :1]==0))
        self.assertTrue(torch.all(x[..., 2:]==2.))
        self.assertTrue(torch.all(g[..., 1:]==1.5))

    def test_tiny_paired_replay(self):
        gen = torch.Generator().manual_seed(3)
        raw = [{k:(torch.randn(n,4,5,generator=gen),torch.randn(n,4,3,4,generator=gen))
                for k in ('dinov2','siglip2')} for n in (6,2)]
        kinds = ['dinov2','siglip2']
        stats, data = normalize(raw,kinds,'cpu')
        y = torch.rand(6,9,generator=gen)
        y[:,:2] = 1
        cfg = dict(width=8,dropout=.1,temperature=2.,lr=.0012,decay=.04,epochs=1,
                   batch=3,portion_weight=2.5,numeric_weight=6.)
        initial, final_rng = [], []
        for masked in (False,True):
            dims = [5,4] if masked else [0,0]
            if masked:
                for pair,n in zip(data,dims,strict=True):
                    for x in pair:
                        x[..., :n].zero_()
            params = dict(cfg,zero_standardized_prefix=dims)
            initial.append(init_digest(42,data,y,self.names,params))
            with tempfile.TemporaryDirectory() as directory:
                args = SimpleNamespace(device='cpu',out=Path(directory))
                output = fit(args,params,y,self.names,kinds,42,data,stats)
                final_rng.append(torch.get_rng_state())
                state = torch.load(args.out/'seed-42.pt',weights_only=True)
                inputs = {'siglip2':raw[1]['siglip2']} if masked else raw[1]
                restored = replay_checkpoint(state,inputs,'cpu')
                self.assertTrue(all(torch.equal(a,b) for a,b in zip(output,restored,strict=True)))
        self.assertEqual(initial[0],initial[1])
        self.assertTrue(torch.equal(*final_rng))

    def test_abstention_does_not_change_denominator(self):
        arr = self.array(.13,.02)
        rule = policy(self.cfg,'C',False)
        ok = self.source()
        abstain = {'x':dict(status='parse_failed',truncated=True)}
        single = predict(self.names,arr,self.ids,[ok],rule,True)
        both = predict(self.names,arr,self.ids,[ok,abstain],rule,True)
        self.assertEqual(len(single[0]['record']['items']),1)
        self.assertEqual(both[0]['record']['items'],[])


if __name__ == '__main__':
    unittest.main()
