"""Recompute held-out metrics locally. Run with Python >=3.11 and NumPy. No Test calibration."""
from pathlib import Path
import csv,json,hashlib
import numpy as np

from check_table import check
if not __debug__: raise RuntimeError("Enable assertions")
here=Path(__file__).resolve().parent
base=here.parents[3]/'outputs/judge-and-delta-20261228-2244'
repo=base.parents[1]
arch=repo/'outputs/foodlens-4090d-20261225-191100/first-round'
job=base/'delta'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf8'))
def rows(p): return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines()]
def edges(records):
    items=[{(x['name'],x['weight_g']) for x in r['target']['items']} for r in records]
    return np.array([i for i in range(len(records)-1) if items[i] and items[i]<items[i+1] and records[i]['target']['total_weight_g']<records[i+1]['target']['total_weight_g']])
def bootstrap(n,cluster=None):
    # Circular 10-image blocks or whole connected chains, matching the prior protocol.
    rng=np.random.default_rng(42)
    if cluster is not None:
        groups=int(cluster.max())+1
        draw=rng.integers(0,groups,(5000,groups))
        counts=np.array([np.bincount(s,minlength=groups) for s in draw])[:,cluster]
    else:
        draw=(rng.integers(0,n,(5000,(n+9)//10,1))+np.arange(10))%n
        counts=np.array([np.bincount(s,minlength=n) for s in draw.reshape(5000,-1)[:,:n]])
    return counts/counts.sum(axis=1,keepdims=True)
assert __debug__
trainfile=repo/'data/annotations/train.jsonl'; valfile=trainfile.with_name('val.jsonl')
train,val=rows(trainfile),rows(valfile)
assert all(x['split']=='train' for x in train) and all(x['split']=='val' for x in val)
assert len(train)==2338 and len(edges(train))==1159
ids=[x['dish_id'] for x in val]
assert len(ids)==len(set(ids))==414 and not set(ids)&{x['dish_id'] for x in train}
e=edges(val); chain=np.cumsum(np.r_[True,np.diff(e)!=1])-1
assert (len(e),len(set(e)|set(e+1)),1+max(chain))==(239,352,113)
fields=['total_weight_g','total_calories_kcal','protein_g','fat_g','carbohydrate_g']
target=np.array([[r['target'][k] for k in fields] for r in val],float)
w={'image':bootstrap(414),'increment':bootstrap(239,chain)}
def metrics(r):
    return {'image_MSE':np.square(r),'image_MAE':np.abs(r),'increment_MAE':np.abs(r[e+1]-r[e])}
def comparison(x,y,key):
    mean=x.mean(0); old=y.mean(0)
    ci=np.quantile(w[key.split('_')[0]]@(x-y),[.025,.975],axis=0)
    return mean,old,mean-old,ci[0],ci[1]
def history():
    z=np.load(arch/'derived/A.npz',allow_pickle=False)
    zseed=np.load(arch/'derived/seed_residuals.npz',allow_pickle=False)
    assert np.array_equal(z['edges'],e)
    summary=[]
    for prefix,seeds in [('quant','2026/123/777'),('rep','19/2027/87'),('quant3','314/159/265')]:
        for metric,suffix in [('image_MSE','single'),('increment_MAE','increments')]:
            with (arch/('tables/A_'+suffix+'.csv')).open(encoding='utf-8-sig') as f:
                table=list(csv.DictReader(f))
            for other in ['B','C']:
                x=metrics(z[prefix+'D'])[metric][:,1];y=metrics(z[prefix+other])[metric][:,1]
                a,b,delta,l,h=comparison(x,y,metric)
                r,=[r for r in table if r['group']==prefix and r['metric']=='kcal_'+metric[-3:] and r['arm']=='D' and r['vs']==other]
                assert np.allclose([a,b,delta,l,h],[float(r[j]) for j in ['value','baseline','delta','lo95','hi95']],atol=1e-7,rtol=0)
                wins=sum(metrics(zseed[s+'D'])[metric].mean()<metrics(zseed[s+other])[metric].mean() for s in seeds.split('/'))
                summary.append(dict(gpu='4090D',seeds=seeds,comparison='D-'+other,target='kcal',metric=metric,real=a,baseline=b,difference=delta,lo95=l,hi95=h,better_seeds=wins))
    check('archived_delta_verified.csv',summary)
    for m in ('image_MSE','increment_MAE'):
        for c in ('D-B','D-C'):
            a=[r for r in summary if r['metric']==m and r['comparison']==c]
            print('historical',m,c,'seed wins',sum(v['better_seeds'] for v in a),'/9; delta',[round(v['difference'],3) for v in a])
    return summary

def current():
    plan=read(job/'plan.json')
    assert plan['targets']==fields and plan['config']['seeds']==[2026,123,777]
    for f in (trainfile,valfile,here/'run_delta.py'):
        assert sha(f) in plan['files'].values(),f
    models={}; by_seed={}; absolute=[]; single=[]; contrasts=[]
    for tag in 'ABCD':
        d=job/tag; info=read(d/'protocol.json'); seal=read(d/'sealed.json')
        assert seal['plan']==sha(job/'plan.json')
        for k,v in seal['files'].items(): assert sha(d/k)==v,k
        assert info['train']==2338 and info['validation']==414 and info['features']==plan['features']
        assert info['pairs']==(0 if tag=='A' else 1159)
        cfg=info['config'].copy()
        assert cfg.pop('shuffle_after',False)==(tag=='C')
        assert cfg==dict(plan['config'],pair_weight=0.0 if tag in 'AB' else 0.6)
        if tag=='C':
            sh=[read(d/f'shuffle-{s}.json') for s in cfg['seeds']]
            assert sum(x['links'] for x in sh)==55200 and all(x['invalid']==0 and x['moved']==x['links'] for x in sh)
        raw=read(d/'quantities.json')
        assert raw['ids']==ids
        ensemble=np.array(raw['totals'],float)
        assert ensemble.shape==(414,5) and np.isfinite(ensemble).all() and (ensemble>=0).all()
        preds=[]; by_seed[tag]={}
        for s in (2026,777,123):
            q=read(d/f'prediction-{s}.json')
            assert q['ids']==ids and q['seed']==s
            assert q['encoders']==(['siglip2'] if s==123 else ['dinov2','siglip2'])
            a=np.array(q['totals'],float); preds.append(a)
            by_seed[tag][s]=metrics(a-target)
            single.append(dict(arm=tag,seed=s,**{k:v[:,1].mean() for k,v in by_seed[tag][s].items()}))
        assert np.allclose(ensemble,np.mean(preds,axis=0),atol=.0002,rtol=1e-6)
        models[tag]=metrics(ensemble-target)
        for j,field in enumerate(fields):
            absolute.append(dict(arm=tag,field=field,**{k:v[:,j].mean() for k,v in models[tag].items()}))
    for left,right in [('D','B'),('D','C'),('B','A'),('D','A'),('C','B')]:
        for m in ('image_MSE','image_MAE','increment_MAE'):
            x,y=models[left][m],models[right][m]
            a,b,delta,l,h=comparison(x,y,m)
            for j,field in enumerate(fields):
                wins=sum(by_seed[left][s][m][:,j].mean()<by_seed[right][s][m][:,j].mean() for s in by_seed[left])
                contrasts.append(dict(comparison=left+'-'+right,field=field,metric=m,n=len(x),value=a[j],baseline=b[j],difference=delta[j],change_pct=100*delta[j]/b[j],lo95=l[j],hi95=h[j],better_seeds=wins))
    check('delta_scores.csv',absolute);check('delta_contrasts.csv',contrasts);check('delta_per_seed.csv',single)
    for r in absolute:
        if r['field']==fields[1]:print(r['arm'],*[f'{k}={r[k]:.5f}' for k in ['image_MSE','image_MAE','increment_MAE']])
    for r in contrasts:
        if r['field']==fields[1] and r['comparison'] in ['D-B','D-C','D-A']:
            print(r['comparison'],r['metric'],*[round(r[k],4) for k in ['difference','change_pct','lo95','hi95','better_seeds']])
    print('all 12 models, 414 images, 239 increments, 113 chains verified')
if __name__=='__main__':
    for evidence in (here/'delta').rglob('*.json'):
        assert sha(evidence)==sha(job/evidence.relative_to(here/'delta')), evidence
    current()
    import sys
    if '--history' in sys.argv:
        history()
