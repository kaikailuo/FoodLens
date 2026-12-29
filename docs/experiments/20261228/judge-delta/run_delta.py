"""New validation-only, four-arm QuantityNet replication on the fixed S3 seeds. No selection or test access."""
import json,sys,os,time,subprocess,hashlib,gc
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import torch
from scripts import loop_quantity as q
from foodlens.runtime import write_json
from foodlens.data import read_jsonl
from scripts.ensemble import sha
from scripts.rgb_nutrition import TOTAL_FIELDS

def now():return datetime.now(timezone.utc).isoformat()
def log(*x):print(now(),*x,flush=True)
def read(p):return json.loads(p.read_text())
assert __debug__
root=Path(__file__).parent/'delta'
root.mkdir(exist_ok=False)
A=Path(os.environ['A'])
data=Path(os.environ['DATA'])
x=A/'rgb-20261223'
l=A/'loop-20261223'
rgb=x/'locked-rgb'
cfg=Path('configs/loop/quantity.json')
zero=cfg.with_name('quantity-control.json')
orig=read(l/'quant-difference/protocol.json')
assert read(cfg)==orig['config'] and read(zero)==dict(read(cfg),pair_weight=0.0)
assert read(cfg)['seeds']==[2026,123,777] and read(cfg)['pair_weight']==.6
assert read(cfg)['epochs']==46 and read(cfg)['pair_batch']==16
assert list(TOTAL_FIELDS)==['total_weight_g','total_calories_kcal','protein_g','fat_g','carbohydrate_g'],TOTAL_FIELDS
trfile=data/'annotations/train.jsonl'
va=data/'annotations/val.jsonl'
assert sha(trfile)=='29a3742405361c00f8f8908bec7c5944a762b3e5529e5fd9e84d6bc95265c856'
assert sha(va)=='d0ea314b21c6d97dd3a592f444ac9143024cc91a131facc9343bf42bea086ccc'
train=read_jsonl(trfile)
assert len(train)==2338 and len(q.training_pairs(train))==1159
vrows=read_jsonl(rgb/'nutrition-val.jsonl')
ids=[v['id'] for v in vrows]
assert all(set(v)=={'id','image'} for v in vrows) and len(ids)==len(set(ids))==414
assert not set(ids)&{v['dish_id'] for v in train}
arms={'A':('plain single images',False,zero,False),'B':('same extra examples, zero weight',True,zero,False),
      'C':('random reassignment of second endpoint, weight 0.6',True,cfg,True),'D':('real training pairs, weight 0.6',True,cfg,False)}
files=[trfile,va,cfg,zero,rgb/'nutrition-train.jsonl',rgb/'nutrition-val.jsonl',Path(__file__),Path('scripts/loop_quantity.py'),Path('scripts/loop_meal.py'),Path('scripts/night_shuffle.py'),l/'quant-difference/protocol.json']
plan=dict(created=now(),replication='same three starting seeds as the existing S3 quantity branch, new GPU; not three new random seeds',targets=list(TOTAL_FIELDS),primary=['kcal MSE, 414 images','kcal increment MAE, 239 pairs'],comparisons=['D-B: loss given identical exposure','D-C: real versus shuffled pairing','B-A: extra images and sampling','D-A: overall'],ci='paired bootstrap 5000 draws seed 42, length 10 circular image blocks or whole pair chains',arms={k:v[0] for k,v in arms.items()},config=read(cfg),features=orig['features'],files={str(f):sha(f) for f in files},git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),gpu=torch.cuda.get_device_name(),pytorch=str(torch.__version__),cuda=torch.version.cuda,train=2338,train_pairs=1159,validation=414)
write_json(root/'plan.json',plan)
log('PLAN',sha(root/'plan.json'),torch.cuda.mem_get_info())
assert torch.cuda.mem_get_info()[0]>4*2**30
original_fit=q.fit
def capture(*args,**kwargs):
    ret=original_fit(*args,**kwargs)
    write_json(args[0].out/f'prediction-{args[2]}.json',dict(seed=args[2],ids=ids,encoders=args[3],totals=ret[0][:,:5].tolist()))
    return ret
q.fit=capture
for arm,(label,diff,c,shuffle) in arms.items():
    start=time.monotonic()
    log('START',arm,label)
    o=root/arm
    q.main(SimpleNamespace(out=o,data=data,rgb=rgb,features=[x/'large'],config=c,encoders=['dinov2','siglip2'],device='cuda',differences=diff,shuffle_after=shuffle))
    p=read(o/'protocol.json')
    assert p['features']==orig['features'] and p['train']==2338 and p['validation']==414
    raw=read(o/'quantities.json')
    assert raw['ids']==ids and len(raw['totals'])==414
    assert p['pairs']==(1159 if diff else 0)
    for name,h in p['checkpoints'].items(): assert sha(o/name)==h
    if shuffle:
        stats=Counter()
        for e in o.glob('shuffle-*.json'):stats.update(read(e))
        assert stats['moved']==stats['links']==55200 and stats['invalid']==0,stats
        log('SHUFFLE',dict(stats))
    write_json(o/'sealed.json',dict(finished=now(),plan=sha(root/'plan.json'),seconds=time.monotonic()-start,files={f.name:sha(f) for f in o.glob('*.json')}))
    log('SEALED',arm,sha(o/'sealed.json'),round(time.monotonic()-start,2))
    gc.collect()
    torch.cuda.empty_cache()
log('ALL FOUR SEALED')
