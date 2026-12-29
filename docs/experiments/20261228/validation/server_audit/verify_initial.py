"""Use only in the original verified server tree, after checking inventory/files.csv. No optimization."""
from pathlib import Path
import csv, json, torch, hashlib
from dataclasses import replace
from foodlens.checkpoint import seed_everything
from foodlens.data import TrainStatistics, read_jsonl
from foodlens.ingredients import IngredientVocabulary
from foodlens.hybrid_b import HybridB,GridHybrid,transplant
from foodlens.models import ModelConfig
from foodlens.training import restore_model
from foodlens.runtime import runtime
from torchvision.models import resnet18
from scripts.supp_transfer import signatures, schedule,digest
read=lambda p:json.loads(p.read_text())
root=Path('artifacts/supplement-20261228-120919')
t=root/'transfer'
torch.set_num_threads(2)
runtime('cuda','bf16',True)
tr=read_jsonl(Path('../data/annotations/train.jsonl'))
stats=TrainStatistics.fit(tr)
vocab=IngredientVocabulary.fit(tr)
s=read(t/'source.json')
bn,_,bc=restore_model(Path(s['caption']))
rn=resnet18(weights=None)
rn.load_state_dict(torch.load(s['imagenet'],map_location='cpu',weights_only=True))
im=torch.nn.Sequential(*list(rn.children())[:-2]).eval()
cfg=ModelConfig(**read(Path('configs/train_hybrid.json'))['model'])
arms={**read(Path('configs/supp_transfer.json'))['arms'],**read(Path('configs/supp_slow.json'))['arms']}
for seed in (42,2027,3407):
 ok=[]
 for arm,spec in arms.items():
  dest=t/arm/str(seed)
  seed_everything(seed)
  net=(GridHybrid if arm=='T0' else HybridB)(len(vocab),replace(cfg,pretrained=False))
  net.config=cfg
  net.initialize_regression(stats)
  initial=read(dest/'initial.json')
  before=signatures(net)
  assert before==initial['before'],(arm,seed)
  if arm!='T0': assert before==read(t/f'common_{seed}.json')
  if arm=='T5': net.visual.features.load_state_dict(im.state_dict(),strict=True)
  else: assert transplant(net,bn,encoder=spec['encoder'],decoder=spec['decoder'])==initial['copied']
  assert signatures(net)==initial['after']
  ok.append((arm,len(initial['copied'])))
 print('before/after',seed,ok,flush=True)
hist=read(Path('../../FoodLens-sync-20261222/foodlens_engineering/artifacts/all-4090-20261223-1233/visual/hybrid/run.json'))
print('Historical transfer',str(hist['transfer'])[:530])
print('S0 Hybrid source hashes',hist['input_hashes'])
print('train, val image manifest',len(tr),len(read_jsonl(t/'rgb_val.jsonl')))
