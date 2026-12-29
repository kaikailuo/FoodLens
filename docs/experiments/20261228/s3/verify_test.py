"""Read-only verification from raw RGB-test predictions. No model or FoodLens imports.
Run with Python 3.12 and NumPy. Optionally give annotations/test.jsonl as argument.
Without annotations the seal, source checks and paired CSV can still be inspected.
"""
from pathlib import Path
import csv, hashlib, json, math, sys, unicodedata
from collections import defaultdict
from datetime import datetime
import numpy as np

if not __debug__: raise RuntimeError('Enable assertions.')
here = Path(__file__).resolve().parent
root = here.parents[3] / 'outputs/s3-final-20261228-1315'
s3, s0 = root/'server', root/'archive_S0'
def read(p): return json.loads(p.read_text('utf8'))
def rows(p): return [json.loads(x) for x in p.read_text('utf8').splitlines()]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def equal(a,b): np.testing.assert_allclose(a,b,atol=1e-8,rtol=1e-10)

freeze=read(s3/'freeze.json')
inp=freeze['inputs']
seal=read(s3/'S3.sealed.json')
assert seal['freeze']==sha(s3/'freeze.json')==(s3/'freeze.sha256').read_text().split()[0]=='6c9494d0316abd515fc5dfe639310d6126753f5d7578bcb0c937dabd2cee5a02'
assert sha(s3/'run_s3.py')==inp['script']
assert sha(root/'evidence/sources.json')=='48bf61d52db95223884f100e4f163b28b3524de993940a7110049c4c803de1c5'
assert sha(root/'evidence/images.csv')==inp['images_inventory']
for name,digest in inp['source'].items():
    assert sha(root/'source'/name)==digest,name
print('PASS frozen source files',len(inp['source']))
assert sha(s3/'S3.jsonl')==seal['prediction']=='7cb7181b6d57154c76a85ebf842816098acb4e80aa257da92f34d34a2260470e'
assert sha(s0/'nutrition.jsonl')==inp['S0']==read(s0/'meal.sealed.json')['prediction']
assert sha(s0/'meal.sealed.json')==inp['historical_seal']
assert sha(s0/'meal-test.json')=='3a7d9715496013bcad30dfb0485ad56bb5644f5536657a8c072801053ad8cf52'
assert sha(s0/'meal-494.json')=='7ab3a7e50c07b308c298bab2c32fe213a2dbcc3c16f415d739b57ba6bdfb7f5a'
assert seal['manifest']==inp['test_manifest']==read(s0/'meal.sealed.json')['manifest']
score_start=(s3/'score.log').read_text('utf8').splitlines()[0].split()[1]
assert datetime.fromisoformat(freeze['time'])<datetime.fromisoformat(seal['time'])<datetime.fromisoformat(score_start)
timing=read(s3/'timings.json')
assert timing['total_parameters']==sum(timing['parameters'].values())==1455419201
costs={r['system']:r for r in csv.DictReader((root/'evidence/systems.csv').read_text('utf-8-sig').splitlines())}
assert int(costs['S0']['full_parameters'])==6092299676 and int(costs['S3']['full_parameters'])==timing['total_parameters']
assert sum(v for k,v in timing['parameters'].items() if k not in ('dinov2','siglip2'))==int(costs['S3']['head_parameters'])
assert timing['samples']==freeze['samples']==seal['n']==506
assert len(inp['weights'])==8
assert inp['selection']==dict(threshold=.18,minimum=.75,shrink=.45,vote=0.,portion=0.)
sets=[rows(s0/'nutrition.jsonl'),rows(s3/'S3.jsonl')]
uids=[r['id'] for r in sets[0]]
assert len(uids)==len(set(uids))==506 and uids==[r['id'] for r in sets[1]]
assert all(r['status']=='ok' and not r.get('failures') and not r.get('truncated') for ds in sets for r in ds)
print('PASS seals, S0/S3 paired, 506 unique IDs, chronology and parameter counts')
target=Path(sys.argv[1]) if len(sys.argv)>1 else root.parents[1]/'data/annotations/test.jsonl'
if not target.exists():
    if len(sys.argv)>1: raise FileNotFoundError(target)
    print('For independent scoring, supply the original annotations/test.jsonl as the first argument.')
    sys.exit(0)
assert sha(target)==inp['annotation']
test=rows(target)
assert all(r['split']=='test' for r in test) and uids==[r['dish_id'] for r in test]
rgb=''.join(json.dumps(dict(id=m['dish_id'],image=m['image']),ensure_ascii=False)+'\n' for m in test)
assert hashlib.sha256(rgb.encode()).hexdigest()==seal['manifest']
images=[r for r in csv.DictReader((root/'evidence/images.csv').read_text('utf-8-sig').splitlines()) if r['split']=='test']
assert [(r['id'],r['path']) for r in images]==[(r['dish_id'],r['image']) for r in test]
if '--images' in sys.argv:
    base=target.resolve().parents[1]
    for r in images:
        path=(base/r['path']).resolve()
        assert path.is_relative_to((base/'images/test').resolve()) and sha(path)==r['sha256'],r['id']
    print('PASS original RGB image bytes against frozen inventory',len(images))
fields=['total_weight_g','total_calories_kcal','protein_g','fat_g','carbohydrate_g']
def amounts(r):
    assert set(r)=={'items',*fields} and isinstance(r['items'],list)
    z=defaultdict(float)
    for a in r['items']:
        k=' '.join(unicodedata.normalize('NFKC',a['name']).lower().split())
        assert k and set(a)=={'name','weight_g'} and math.isfinite(a['weight_g']) and a['weight_g']>=0
        z[k]+=a['weight_g']
    assert all(math.isfinite(r[k]) and r[k]>=0 for k in fields)
    return z
def vector(g,y):
    gq,pq=amounts(g),amounts(y)
    both=gq.keys()&pq.keys()
    allkeys=gq.keys()|pq.keys()
    a,b,c=len(both),len(pq)-len(both),len(gq)-len(both)
    v=[a,b,c,2*a/(2*a+b+c) if allkeys else 1.]
    for keys in [both,allkeys]:
        e=[abs(gq.get(k,0)-pq.get(k,0)) for k in keys]
        v.extend([len(e),math.fsum(e),math.fsum(d*d for d in e)])
    for k in fields:
        e=abs(y[k]-g[k])
        v.extend([e,e**2])
    return v
def aggregate(x,n):
    tp,fp,fn,m=x[:,:4].T
    v=dict(tp=tp,fp=fp,fn=fn,name_micro_precision=tp/(tp+fp),name_micro_recall=tp/(tp+fn),
           name_micro_f1=2*tp/(2*tp+fp+fn),name_macro_f1=m/n)
    for i,k in [(4,'weight_matched'),(7,'weight_union')]:
        v[k+'.mae']=x[:,i+1]/x[:,i]
        v[k+'.mse']=x[:,i+2]/x[:,i]
    for j,k in enumerate(fields):
        v[k+'.mae']=x[:,10+2*j]/n
        v[k+'.mse']=x[:,11+2*j]/n
    return v
def fetch(y,k):
    if '.' not in k: return y[k]
    a,b=k.split('.')
    return y['totals'][a][b] if a in fields else y[a][b]
def compute(n):
    omit=set(inp['excluded']) if n==494 else set()
    chosen=[i for i,key in enumerate(uids) if key not in omit]
    assert len(chosen)==n
    reports=[read(s0/('meal-test.json' if n==506 else 'meal-494.json')),read(s3/f'S3-{n}.json')]
    paired=read(s3/f'paired-{n}.json')
    allx=[]
    for report,pred in zip(reports,sets):
        assert report['samples']==n and report['schema_valid_rate']==report['json_valid_rate']==1
        assert not any(report[k] for k in ('missing_predictions','parse_failed','schema_failed','inference_failed','truncation_rate'))
        v=np.array([vector(test[i]['target'],pred[i]['record']) for i in chosen])
        allx.append(v)
        assert [r['id'] for r in report['per_sample']]==[uids[i] for i in chosen]
        equal(v[:,:3],[[r[k] for k in ('tp','fp','fn')] for r in report['per_sample']])
        assert v[:,4].sum()==report['weight_matched']['count'] and v[:,7].sum()==report['weight_union']['count']
        for k,values in aggregate(v.sum(0,keepdims=True),n).items():equal(values[0],fetch(report,k))
    rng=np.random.default_rng(42)
    starts=rng.integers(n,size=(5000,(n+9)//10))
    draws=((starts[:,:,None]+np.arange(10))%n).reshape(5000,-1)[:,:n]
    multiplicity=np.array([np.bincount(row,minlength=n) for row in draws],dtype=float)
    scores=[aggregate(multiplicity@x,n) for x in allx]
    result={}
    for k in scores[0]:
        a,b=[fetch(r,k) for r in reports]
        low,high=np.quantile(scores[1][k]-scores[0][k],[.025,.975])
        if k in paired:
            equal([a,b,b-a],[paired[k][u] for u in ('baseline','proposed','delta')])
            if paired[k].get('block10_interval'):equal([low,high],paired[k]['block10_interval'])
        result[k]=[a,b,b-a,float(low),float(high)]
    for k in ('BLEU-4','METEOR','ROUGE-L','CIDEr-D'):
        a,b=[r['text']['scores'][k] for r in reports]
        equal([a,b,b-a],[paired[k][u] for u in ('baseline','proposed','delta')])
        ci=[None,None]
        if k in ('ROUGE-L','CIDEr-D'):
            delta=np.array([reports[1]['text']['per_sample'][uids[i]][k]-reports[0]['text']['per_sample'][uids[i]][k] for i in chosen])
            equal(np.mean(delta),b-a)
            ci=np.quantile(multiplicity@delta/n,[.025,.975]).tolist()
            if k=='CIDEr-D':equal(ci,paired[k]['block10_interval'])
        result[k]=[a,b,b-a,*ci]
    print('PASS',n,'all structural scores, per-image counts, text archive consistency and paired intervals')
    for k,r in result.items():print(n,k,*('' if x is None else round(x,7) for x in r))
    for col,field in [(3,'image F1'),(10,'weight MAE'),(12,'kcal MAE')]:
        err=(allx[1][:,col]-allx[0][:,col])*(1 if col==3 else -1)
        print(n,field,'S3 improved/equal/worse',int(sum(err>1e-7)),int(sum(abs(err)<=1e-7)),int(sum(err < -1e-7)))
    if n==506:
        errors=np.stack([arr[:,12] for arr in allx],axis=1)
        print('506 kcal absolute errors S0/S3 median, p95 and max',np.percentile(errors,[50,95,100],axis=0).round(4).tolist())
        print('506 kcal absolute errors > 100 S0/S3',(errors>100).sum(0).tolist())
        delta=errors[:,1]**2-errors[:,0]**2
        equal(delta.mean(),result['total_calories_kcal.mse'][2])
        for i in (delta.argmin(),delta.argmax()):
            print('506 extreme kcal squared-error change',uids[i],'S0/S3 absolute errors',errors[i].round(4).tolist(),'contribution to MSE delta',round(float(delta[i]/n),6))
    return result
if __name__=='__main__':
    result={n:compute(n) for n in (506,494)}
    audited=list(csv.reader((here/'paired_scores.csv').read_text('utf-8-sig').splitlines()))
    assert audited[0]==['n','metric','S0','S3','S3_minus_S0','block10_lo95','block10_hi95']
    expected=[(str(n),k,v) for n,rs in result.items() for k,v in rs.items()]
    for row,(n,k,v) in zip(audited[1:],expected,strict=True):
        assert row[:2]==[n,k]
        for cell,value in zip(row[2:],v,strict=True):
            if value is None:assert cell==''
            else:equal(float(cell),value)
    print('PASS CSV matches all',len(expected),'rows')
