"""Use only on the original trusted AutoDL tree. First verify inventory/new_weights.csv. No training."""
from pathlib import Path
import json,csv,hashlib,os
root=Path('artifacts/supplement-20261228-120919')
def read(p): return json.loads(p.read_text())
def sha(p):
 with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
for row in csv.DictReader((root/'inventory/files.csv').open(encoding='utf-8-sig')):
 p=Path(row['path'])
 if p.name=='test.jsonl': assert sha(p)==row['sha256']
 if str(p).startswith('/tmp/'): assert sha(root/'server-only/novel'/p.name)==row['sha256']
print('9 input hashes OK',flush=True)
import torch
from torchvision.models import resnet18
from foodlens.runtime import runtime
from foodlens.data import RGBManifestDataset
from foodlens.hybrid_b import restore_supplement,generate_batch
from foodlens.training import restore_model
from concurrent.futures import ThreadPoolExecutor
torch.set_num_threads(2)
runtime('cuda','bf16',True)
assert torch.cuda.mem_get_info()[0]>5*1024**3
t=root/'transfer'
s=read(t/'source.json')
def sig(tensors):return {k:hashlib.sha256(v.detach().contiguous().cpu().numpy().tobytes()).hexdigest() for k,v in tensors.items()}
assert sha(Path(s['caption']))=='a951c78445a2b0afea5519439d29a65890c46f61ba44acde313e2f1fdfa08481'
bn,_,bc=restore_model(Path(s['caption']))
assert sig(bn.state_dict())==s['source_tensor_hashes']
print('B',bc['metadata']['model_family'],bc['metadata']['train_config']['method'],bc['step'],len(s['source_tensor_hashes']),flush=True)
assert sha(Path(s['imagenet']))==s['imagenet_sha256']
rn=resnet18(weights=None)
rn.load_state_dict(torch.load(s['imagenet'],weights_only=True,map_location='cpu'),strict=True)
init_im={'visual.features.'+k:v for k,v in sig(torch.nn.Sequential(*list(rn.children())[:-2]).state_dict()).items()}
ds=RGBManifestDataset(t/'rgb_val.jsonl',Path('../data'))
with ThreadPoolExecutor(max_workers=4) as pool: x=torch.stack([r['image'] for r in pool.map(ds.__getitem__,range(len(ds)))]).cuda()
assert len(ds)==414
res=[]
for p in sorted(t.glob('T*/*/best.pt')):
 arm,seed=p.parts[-3:-1]
 init=read(p.parent/'initial.json')
 src=init_im if arm=='T5' else s['source_tensor_hashes']
 assert all(src[k]==init['after'][k] for k in init['copied'])
 m,v,ck=restore_supplement(p,'cuda')
 a=sig(m.state_dict())
 assert all(a[k]==h for k,h in init['after'].items() if k.startswith('visual.features.'))
 assert all(w.requires_grad!=k.startswith('visual.features.') for k,w in m.named_parameters())
 assert ck['step']==147*read(p.parent/'summary.json')['best_epoch']
 old=read(p.parent/'predictions.json')
 pred=[r for b in x.split(128) for r in generate_batch(m,b,v)]
 assert len(pred)==len(old)==len(ds)
 eq=sum(dict(id=row['id'],**r)==o for row,r,o in zip(ds.rows,pred,old))
 tok=sum(r['raw_token_ids']==o['raw_token_ids'] for r,o in zip(pred,old))
 res.append((arm,seed,eq,tok))
 del m,ck
print('strict checkpoint, RGB, full objects and tokens',res,'exact',sum(i[2] for i in res),flush=True)
