"""Post-freeze descriptive audit only, using frozen V4 heads on 414 validation images."""
import json,torch,hashlib,itertools,numpy as np,contextlib,io
from pathlib import Path
from scripts.loop_formal_meal import visual_data
from scripts.supp_fusion_heads import infer
from scripts.loop_records import output
from scripts.supp_metrics import sufficient_stats,resample,circular_draws
from scripts.ensemble import sha
from foodlens.data import read_jsonl
def read(p):return json.loads(p.read_text())
torch.set_num_threads(2)
r=Path('artifacts/supplement-20261228-120919')
archive=Path('../../FoodLens-boost-20261223/foodlens_engineering/artifacts')
folder=archive/'loop-20261223/meal-extra'
base=archive/'rgb-20261223'
proto=read(folder/'protocol.json')
banks=[base/'large',r/'server-only/novel']
for i,x in enumerate(banks):
    for model in ('dinov2','siglip2'):
        f=x/f'{model}-nutrition-val.pt'
        assert sha(f)==proto['features'][f'{i}/{f.name}']
ids,features=visual_data(base/'locked-rgb/nutrition-val.jsonl',banks,'val')
assert len(ids)==len(set(ids))==414
seeds=[42,777,123]
cfg=dict(threshold=.18,minimum=.75,shrink=.45,vote=0.,portion=0.)
with contextlib.redirect_stdout(io.StringIO()):
    raw={s:infer(folder,proto,s,features,'V4')[0] for s in seeds}
quantity=read(archive/'loop-20261223/quant-difference/quantities.json')
assert quantity['ids']==ids
outputs={};audit={}
for n in (1,2,3):
    for ss in itertools.combinations(seeds,n):
        name='+'.join(map(str,sorted(ss)))
        arr={k:np.mean([raw[s][k] for s in ss],axis=0,dtype=np.float32).astype(float) for k in ('presence','mass','count')}
        arr['totals']=np.array(quantity['totals'])
        result=output(proto['vocabulary'],arr,ids,[],cfg)
        outputs[name]={row['id']:row for row in result}
        if n!=2:
            prev=read_jsonl(r/'fusion/predictions'/('S3.jsonl' if n==3 else 'V4_'+name+'.jsonl'))
            audit[name]=sum(v['record']['items']==z['record']['items'] and v['id']==z['id'] for v,z in zip(result,prev,strict=True))
        for i,k in [(3,'sweet potato'),(8,'arugula')]:
            print('trace',name,ids[i],k,round(float(arr['presence'][i,proto['vocabulary'].index(k)]),6),round(float(arr['count'][i]),4))
path=Path('../data/annotations/val.jsonl')
assert sha(path)=='d0ea314b21c6d97dd3a592f444ac9143024cc91a131facc9343bf42bea086ccc'
truth={a['dish_id']:a['target'] for a in read_jsonl(path)}
assert list(truth)==ids
results={}
w=circular_draws(len(ids))
for name,rows in outputs.items():
    metrics,stats=sufficient_stats(truth,rows)
    results[name]=resample(stats,w)
print('matches',audit)
for a,metrics in results.items():
    vals=[a]
    for k in ('tp','fp','fn','name_micro_f1','weight_matched_mae','weight_union_mae'):
        m=metrics[k]
        vals.append(round(float(m[0]),7))
        if k.startswith('name') or 'mae' in k:
            d=results['42+123+777'][k]-m
            vals.extend(round(float(v),7) for v in (d[0],*np.quantile(d[1:],[.025,.975])))
    print('val',*vals)
