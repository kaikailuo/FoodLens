"""Follow-up tests on synthetic inputs. Never open real Test annotations."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from scripts.ensemble import indexed,sha
from scripts.refine_folds import indices
from scripts.refine_views import weighted_median
from scripts.refine_stack import lists,keep,correction,residual_fit,fit_logistic,probability
from scripts.refine_density import physical,auxiliary
from scripts.refine_caption import ridge_weights
from scripts.refine_locked import guarded,once,validate_rows,require_seal,start_score


class RefitTests(unittest.TestCase):
    def test_chain_folds(self):
        tr,te=indices(np.array([0,0,1,2]),np.array([0,0,1,2]),0)
        self.assertEqual(list(tr),[2,3])
        self.assertEqual(list(te),[0,1])
        with self.assertRaises(ValueError):indices(np.array([0,1,1]),np.array([0,0,1]),0)
        with self.assertRaises(ValueError):indices(np.array([0,0]),np.array([0,0]),0)

    def test_objectives(self):
        vals=torch.tensor([[200.,280.,5.,10.,16.,2.]])
        values=auxiliary(vals,True)
        self.assertEqual(values.tolist(),[[140.,2.5,5.,8.]])
        for use in (True,False):
            torch.testing.assert_close(physical(vals,auxiliary(vals,use),use),vals[:,:5])
        with self.assertRaises(ValueError):auxiliary(torch.zeros(1,6),True)

    def test_thresholds_and_additions(self):
        p=np.array([.3,.95,.7])
        raw=np.array([.7,.65,.6])
        support=np.array([False,False,True])
        self.assertEqual(lists(p,{0},raw,support,4.49,.5),({0},{0},{1,2}))
        self.assertEqual(lists(p,{0},raw,support,4.5,.5),({1},{0,2},{1,2}))
        self.assertEqual(lists(p,{0},raw,~support,4.5,.5)[1],{0,1})
        self.assertEqual(keep(p[None,:],.99).sum(),1)
        with self.assertRaises(ValueError):keep(np.array([[np.nan]]),.5)

    def test_calibration(self):
        rng=np.random.default_rng(18)
        x=rng.standard_normal((150,3))
        y=(x[:,0]>0).astype(float)
        p=probability(x,fit_logistic(x,y,1))
        self.assertGreater(p[y>0].mean(),p[y==0].mean())
        u=correction(x,residual_fit(x,np.ones((150,5)),180))
        np.testing.assert_allclose(u,1,atol=1e-8)
        self.assertEqual(weighted_median(np.array([.9,.1,.5]),np.array([5.,1.,2.])),.9)
        with self.assertRaises(ValueError):weighted_median(np.array([.9]),np.array([0.]))

    def test_ridge_equivalence(self):
        x=torch.tensor([[1.,2.],[.3,1.],[-1.,4.],[1.7,-3.]],dtype=torch.float64)
        y=torch.tensor([[1.,1.],[.5,-.5]],dtype=torch.float64)
        w=ridge_weights([x],[y],1.)
        z=torch.nn.functional.normalize(x-x.mean(0))
        q=torch.nn.functional.normalize(y-x.mean(0))
        expected=q@z.T@torch.linalg.inv(z@z.T+torch.eye(4,dtype=x.dtype))
        expected=expected+(1-expected.sum(1,keepdim=True))/len(x)
        torch.testing.assert_close(w,expected)
        torch.testing.assert_close(w.sum(1),torch.ones(2,dtype=x.dtype))
        with self.assertRaises(ValueError):ridge_weights([x],[y],0)


class SealTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.m=self.root/'rgb.jsonl'
        self.p=self.root/'candidate.jsonl'
        self.f=self.root/'freeze.json'
        self.rows=[{'id':str(i),'image':f'{i}.png'} for i in range(2)]
        self.preds=[{'id':str(i),'caption':'a bowl','status':'ok','source_index':1} for i in range(2)]
        for path,records in [(self.m,self.rows),(self.p,self.preds)]:
            path.write_text(''.join(json.dumps(r)+'\n' for r in records))
        once(self.f,dict(split='test'))

    def seal(self):
        once(self.root/'sealed.json',dict(n=2,freeze=sha(self.f),manifest=sha(self.m),prediction=sha(self.p),split='test'))

    def test_alignment_and_answer_isolation(self):
        truth,pred=indexed(self.m),indexed(self.p)
        self.assertEqual(validate_rows(truth,pred,2),2)
        for q in [dict(reversed(list(pred.items()))),{'0':self.preds[0]},dict(pred,extra=self.preds[1])]:
            with self.assertRaises(ValueError):validate_rows(truth,q,2)
        truth['0']['caption']='forbidden'
        with self.assertRaises(ValueError):validate_rows(truth,pred,2)
        self.p.write_text(self.p.read_text()+json.dumps(self.preds[0])+'\n')
        with self.assertRaises(ValueError):indexed(self.p)

    def test_immutable_and_single_use(self):
        with self.assertRaises(ValueError):start_score(self.root)
        self.seal()
        require_seal(self.root,self.p,self.m,2)
        with self.assertRaises(FileExistsError):self.seal()
        start_score(self.root)
        with self.assertRaises(ValueError):start_score(self.root)

    def test_tamper_detection(self):
        self.seal()
        digest=sha(self.p)
        self.p.write_text(self.p.read_text().replace('bowl','pot'))
        with self.assertRaises(ValueError):guarded(self.p,digest)
        with self.assertRaises(ValueError):require_seal(self.root,self.p,self.m,2)

    def test_changed_freeze_rejected(self):
        self.seal()
        self.f.write_text('{}')
        with self.assertRaises(ValueError):require_seal(self.root,self.p,self.m,2)
