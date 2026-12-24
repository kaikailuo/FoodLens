"""Python + NumPy. Infer no model. Read archived single-image residuals and construct comparison edges only after prediction."""
import csv,json
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
with (base/'residuals.csv').open(encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))
meta=json.loads((base/'sources.json').read_text('utf8'))
stats=json.loads((base.parent/'validation-diagnostics.json').read_text('utf8'))
assert len(rows)==414 and all(int(r['index'])==i+1 for i,r in enumerate(rows))
assert meta['validation_sha256']==stats['validation_sha256']
starts=np.array([i for i,r in enumerate(rows) if int(r['paired_with_next'])==1])
assert len(starts)==239 and starts[-1]<413
chains=np.cumsum(np.r_[True,np.diff(starts)!=1])-1
C=chains[-1]+1
assert C==113 and np.union1d(starts,starts+1).size==352
rng=np.random.default_rng(42)
B=5000
# Keep intact each run of overlapping pairs, and resample the same runs for both models.
draws=rng.integers(0,C,size=(B,C))
weights=np.bincount(chains)[draws].sum(1)
def col(group,k):
    a=np.array([float(r[group+'.'+k]) for r in rows]); assert np.isfinite(a).all()
    return a
def dif(a):return a[starts+1]-a[starts]
def interval(d):
    reps=np.bincount(chains,weights=d)[draws].sum(1)/weights
    return np.percentile(reps,[2.5,97.5]).tolist()
summary={}
for family,key in [('quant','quantity'),('rep','replication')]:
    results=summary[family]={}
    for k in meta['fields']:
        y=np.zeros(414)
        err=[]
        for model in ['control','difference']:
            v=col(family+'-'+model,k)
            assert np.isclose(np.mean((v-y)**2),stats[key]['mse'][model][k],rtol=1e-8)
            err.append(np.abs(dif(v)-dif(y)))
        a,b=err; d=b-a
        results[k]=dict(control=float(a.mean()),trained=float(b.mean()),change=float(d.mean()),relative=float(d.mean()/a.mean()),interval=interval(d),improved=int((d<0).sum()),tied=int((d==0).sum()),worse=int((d>0).sum()),mse0=float(np.mean(a*a)),mse1=float(np.mean(b*b)),mse_interval=interval(b*b-a*a))
        z=results[k]
        if __name__=='__main__':
            print(f"{family:6} {k:20} {a.mean():6.2f} -> {b.mean():6.2f}   {d.mean():+.2f}  [{z['interval'][0]:+.2f},{z['interval'][1]:+.2f}]  {z['relative']:+.1%}  improved {z['improved']}, worse {z['worse']}")
def check_input(path):
    import hashlib
    blob=Path(path).read_bytes()
    assert hashlib.sha256(blob).hexdigest()==meta['validation_sha256']
    data=[json.loads(x) for x in blob.decode('utf-8-sig').splitlines()]
    def items(r):return {(z['name'],z['weight_g']) for z in r['target']['items']}
    assert len(data)==414 and all(a['split']=='val' for a in data)
    candidates=[i for i,(a,b) in enumerate(zip(data,data[1:])) if items(a) and items(a)<items(b) and a['target']['total_weight_g']<b['target']['total_weight_g']]
    assert np.array_equal(candidates,starts)
    added=[items(data[i+1])-items(data[i]) for i in starts]
    assert sum(len(z)==1 for z in added)==164
    assert not any(len(z)==1 and next(iter(z))[0]=="carrot" for z in added)
    energy=[r['target']['total_calories_kcal'] for r in data]
    assert np.allclose(dif(np.array(energy))[:2],[116.70,84.60])
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:check_input(sys.argv[1])
    print("414 images, 239 eligible pairs, 352 distinct images, 113 runs. 20 archived single-image MSEs matched.")
    archived = json.loads((base/'added-portions.json').read_text('utf8'))
    assert archived.keys() == summary.keys()
    for group, fields in summary.items():
        assert fields.keys() == archived[group].keys()
        for field, values in fields.items():
            reference = archived[group][field]
            assert values.keys() == reference.keys()
            for name, value in values.items():
                np.testing.assert_allclose(value, reference[name], rtol=1e-9, atol=1e-10,
                                           err_msg=f"{group}.{field}.{name}")
    print("All 10 paired comparisons match added-portions.json.")
