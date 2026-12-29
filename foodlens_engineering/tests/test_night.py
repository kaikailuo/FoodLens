import unittest
import numpy as np
import torch
from scripts.night_shuffle import Shuffler, differences
from scripts.loop_quantity import training_pairs


class Matching(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(split='train', dish_id=str(i), target=dict(total_weight_g=i+1,
            items=[dict(name=str(i//2), weight_g=1)] + [dict(name='extra', weight_g=1)]*(i%2)))
            for i in range(32)]

    def test_match(self):
        s = Shuffler(self.rows, 42)
        a = torch.arange(0,32,2)
        b = a+1
        v = a%4
        order = s(a,b,v)
        self.assertEqual(sorted(b[order].tolist()), b.tolist())
        self.assertTrue((b[order] != b).all())
        self.assertTrue((v[order]==v).all())
        self.assertEqual(s.stats['invalid'],0)
        y = torch.arange(96.).view(32,3)
        z = torch.randn_like(y,requires_grad=True)
        state = torch.get_rng_state()
        dp,dy = differences(z[a],z[b],y,a,b,order)
        torch.testing.assert_close(dp,z[b[order]]-z[a])
        torch.testing.assert_close(dy,y[b[order]]-y[a])
        for p,t in ((dp,dy),(z[b]-z[a],y[b]-y[a])):
            grad = torch.autograd.grad(z.sum()+0*torch.nn.functional.smooth_l1_loss(p,t),z)[0]
            torch.testing.assert_close(grad,torch.ones_like(z))
        s(a,b,v)
        self.assertTrue(torch.equal(torch.get_rng_state(),state))

    def test_fallback(self):
        s = Shuffler(self.rows, 1)
        a = np.array([0,0,0])
        self.assertEqual(sorted(s.permutation(a,a+1,a)),[0,1,2])
        self.assertEqual(s.stats['invalid'],3)

    def test_reject(self):
        self.rows[-1]['split']='val'
        with self.assertRaises(ValueError):
            Shuffler(self.rows,1)
        with self.assertRaises(ValueError):
            training_pairs(self.rows)


class Decisions(unittest.TestCase):
    def test_anonymous_coverage(self):
        from scripts.night_stats import save,readcsv,coverage
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'derived').mkdir()
            (root/'tables').mkdir()
            path=root/'derived/cap_control.csv'
            data=[dict(i=i,image=i%1990,failed=int(i==2),truncated=int(i==2)) for i in range(1993)]
            save(path,data)
            coverage(root)
            r,=readcsv(root/'tables/coverage.csv')
            self.assertEqual([r[k] for k in ('n','failed','truncated')],['1993','1','1'])
            data[1]['i']=0
            save(path,data)
            with self.assertRaisesRegex(ValueError,'coverage'):coverage(root)
            save(path,data[:1991])
            with self.assertRaisesRegex(ValueError,'coverage'):coverage(root)

    def test_predicted_count_and_margin(self):
        from scripts.night_lists import policy
        from scripts.loop_decode import category_hint
        self.assertEqual(policy(4.499,'threshold'),policy(4.499,'minimum'))
        self.assertEqual(policy(4.5,'threshold')['minimum'],.75)
        self.assertEqual(policy(4.5,'minimum')['threshold'],.18)
        self.assertEqual(policy(4.5,'threshold')['threshold'],.16)
        self.assertEqual(policy(4.5,'minimum')['minimum'],.90)
        q={'confidence':[.41,.4],'categories':['a','b']}
        self.assertEqual(category_hint(q),'a')
        self.assertEqual(category_hint(q,.05),'')
        self.assertEqual(category_hint(dict(q,confidence=[.55,.49]),.05),'a')
        with self.assertRaises(ValueError):category_hint(dict(q,confidence=[.55]),.05)

    def test_chain_splits(self):
        from scripts.night_oof import folds
        edges=[(0,1),(1,2),(4,5),(9,10)]
        group,fold=folds(15,edges)
        self.assertEqual(len(set(fold)),5)
        self.assertEqual(len(set(group)),11)
        for a,b in edges:self.assertEqual(fold[a],fold[b])
        self.assertTrue(np.array_equal(fold,folds(15,edges)[1]))
        with self.assertRaises(AssertionError):folds(5,[(0,2)])

    def test_statistics(self):
        from scripts.night_stats import spearman,draws
        from scripts.night_candidates import jaccard
        from scipy.stats import spearmanr
        x=np.array([[1,2,3,3],[2,2,3,5]])
        y=np.array([[4,1,2,2],[2,1,2,2]])
        np.testing.assert_allclose(spearman(x,y),[spearmanr(a,b).statistic for a,b in zip(x,y)])
        weights=draws(4,'image',np.array([0,1,1,2]))
        self.assertTrue((weights[:,1]==weights[:,2]).all())
        np.testing.assert_allclose(jaccard([['a'],['a'],['b']]),[.5,.5,0])

    def test_isolation(self):
        from scripts.night_judge import shuffled
        from scripts.loop_quantity import QuantityNet
        from scripts.night_transfer import signatures
        import random
        a='a long caption with some punctuation and extra words.'
        b=shuffled(a,random.Random(42))
        self.assertNotEqual(a,b)
        self.assertEqual(sorted(a.split()),sorted(b.split()))
        cfg={'width':8,'dropout':.1}
        net=QuantityNet((3,3),torch.ones(2)*.5,cfg)
        before=signatures(net)
        with torch.no_grad():next(net.parameters()).add_(1)
        self.assertNotEqual(before['head'],signatures(net)['head'])
