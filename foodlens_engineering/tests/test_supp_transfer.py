"""No data or external weights required. Regression contracts for the new runner."""
import tempfile
from pathlib import Path
import unittest
import torch
from foodlens import training as t
from foodlens.checkpoint import load_checkpoint, save_checkpoint, seed_everything
from foodlens.data import TrainStatistics
from foodlens.decode import predict_hybrid, GenerationConfig
from foodlens.hybrid_b import GridHybrid, HybridB, generate_batch, transplant, restore_supplement
from foodlens.ingredients import IngredientVocabulary
from foodlens.models import CaptionB, Hybrid, ModelConfig
from foodlens.text import SPECIAL
from scripts.supp_transfer import schedule, signatures

class TransferContracts(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.cfg = ModelConfig(backbone='tiny',hidden=16,heads=4,layers=2,feedforward=32,
                               embedding=16,dropout=0.)
        self.v = IngredientVocabulary([*SPECIAL,'a','b','c','d','e'])
        self.images = torch.randn(6,3,32,32)

    def test_common_initial_and_scope(self):
        src = CaptionB(17,self.cfg)
        seed_everything(42)
        v2 = GridHybrid(len(self.v),self.cfg)
        seed_everything(42)
        b = HybridB(len(self.v),self.cfg)
        before = signatures(b)
        self.assertTrue(all(before[k]==v for k,v in signatures(v2).items()))
        copied=transplant(b,src,encoder=True,decoder=True)
        for k,v in signatures(b).items():
            inherits=k.startswith(('visual.features.','grid_projection.','encoder.','decoder.'))
            self.assertEqual(inherits,k in copied)
            self.assertEqual(v,signatures(src)[k] if inherits else before[k])
        with self.assertRaises(ValueError):
            transplant(b,CaptionB(17,self.cfg,global_only=True),encoder=True)
        torch.testing.assert_close(src.eval().memory(self.images),b.eval().encode(self.images)[0])

    def test_original_v2_and_frozen_cache(self):
        v2=Hybrid(len(self.v),self.cfg).eval()
        model=GridHybrid(len(self.v),self.cfg).eval()
        model.load_state_dict(v2.state_dict(),strict=True)
        ids=torch.tensor([[1,4,6],[1,8,0]]*3)
        pos=torch.tensor([[1,2],[1,0]]*3)
        reference=v2(self.images,ids,pos)
        for model in (model,HybridB(len(self.v),self.cfg).eval()):
            y=model(self.images,ids,pos)
            cached=model.from_grid(model.visual.features(self.images),ids,pos)
            for k in y:
                torch.testing.assert_close(y[k],cached[k])
                if not isinstance(model,HybridB):
                    torch.testing.assert_close(y[k],reference[k])
            y['weights'].sum().backward()
            self.assertTrue(all(p.grad is None for p in model.visual.features.parameters()))
            if isinstance(model,HybridB):
                self.assertGreater(model.encoder.layers[0].linear1.weight.grad.norm().item(),0.)

    def test_free_generation_parity_including_budget(self):
        for cls in (GridHybrid,HybridB):
            model=cls(len(self.v),self.cfg).eval()
            for limits in (GenerationConfig(),GenerationConfig(1,1),GenerationConfig(3,2)):
                reference = predict_hybrid(model,self.images,self.v,limits)
                self.assertEqual(generate_batch(model,self.images,self.v,limits),reference)
            with torch.no_grad():
                model.output.bias[5]=float('nan')
            self.assertEqual(generate_batch(model,self.images,self.v),
                             predict_hybrid(model,self.images,self.v))

    def test_full_checkpoint_and_legacy_v2(self):
        with tempfile.TemporaryDirectory() as tmp:
            for cls in (GridHybrid,HybridB):
                m=cls(len(self.v),self.cfg)
                opt=torch.optim.AdamW(m.parameters())
                sch=torch.optim.lr_scheduler.StepLR(opt,5)
                m.output.bias.sum().backward()
                opt.step()
                sch.step()
                p=Path(tmp)/'x.pt'
                save_checkpoint(p,m,opt,sch,vocab=self.v,statistics=TrainStatistics(1,2,[1]*5,[2]*5),
                                metadata=dict(model_family='hybrid'),step=1,progress={'epoch':1})
                random_sample=torch.rand(4)
                restored,v,ck=restore_supplement(p)
                self.assertEqual(v.tokens,self.v.tokens)
                self.assertEqual(ck['step'],1)
                self.assertEqual(signatures(m),signatures(restored))
                op=torch.optim.AdamW(restored.parameters())
                lr=torch.optim.lr_scheduler.StepLR(op,5)
                load_checkpoint(p,restored,op,lr,restore_rng=True)
                self.assertEqual(lr.last_epoch,1)
                self.assertTrue(op.state)
                torch.testing.assert_close(random_sample,torch.rand(4))
                if cls is GridHybrid:
                    self.assertEqual(signatures(m),signatures(t.restore_model(p)[0]))
                else:
                    with self.assertRaises(ValueError):
                        load_checkpoint(p,GridHybrid(len(self.v),self.cfg))

    def test_sampler_independent_of_model_rng(self):
        order,flip=schedule(2338,42,2)
        torch.rand(23)
        for x,y in zip((order,flip),schedule(2338,42,2)):
            self.assertTrue(torch.equal(x,y))
        self.assertEqual(len(order.unique()),2338)
        self.assertTrue(torch.equal(torch.cat(list(t._loader(torch.arange(2338),None,
            t.TrainConfig(seed=42,engineering=True),2,True))),order))

if __name__=='__main__':
    unittest.main()
