"""Read-only, independent FoodLens verification. Uses raw JSON, local annotations and NumPy.
Run with assertions enabled. No FoodLens code is imported. Only validation labels are scored.
"""
from pathlib import Path
from collections import Counter, defaultdict
import csv, json, hashlib, math, statistics, unicodedata
import numpy as np

assert __debug__
here = Path(__file__).resolve().parents[4] / 'outputs/task2-audit-20261228'
base = here / 'supplement-20261228-120919'
data = here.parents[1] / 'data'
mt = base / 'metrics'
fields = ['total_weight_g','total_calories_kcal','protein_g','fat_g','carbohydrate_g']
names = ['weight','kcal','protein','fat','carbohydrate']
def read(p):
    return json.loads(p.read_text('utf-8-sig'))
def lines(p):
    return list(map(json.loads,p.read_text('utf-8-sig').splitlines()))
def table(p):
    return list(csv.DictReader(p.read_text('utf-8-sig').splitlines()))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def eq(x,y,tag=''):
    assert math.isclose(float(x),float(y),abs_tol=1e-8,rel_tol=1e-10), (tag,x,y)
def weights(rec):
    assert set(rec) == {'items',*fields} and isinstance(rec['items'],list)
    assert all(type(rec[k]) in (int,float) and math.isfinite(rec[k]) and rec[k]>=0 for k in fields)
    d=defaultdict(list)
    for i in rec['items']:
        assert set(i)=={'name','weight_g'}
        name=' '.join(unicodedata.normalize('NFKC',i['name']).lower().split())
        w=i['weight_g']
        assert name and type(w) in (int,float) and w>=0 and math.isfinite(w)
        d[name].append(w)
    return {k:math.fsum(lst) for k,lst in d.items()}

manifest=read(mt/'protocol.json')
images=read(base/'inventory/images.json')
assert len(images)==len({r['id'] for r in images})==len({r['sha256'] for r in images})==3258
splits={}
for info in read(data/'sources.json')['nutrition']['splits']:
    p=data/info['path']
    assert sha(p)==info['sha256']
    ids=[(r['dish_id'],r['image'],r['split']) for r in lines(p)]
    assert ids==[(r['id'],r['path'],r['split']) for r in images if r['split']==p.stem]
    assert len(ids)==info['records']
    splits[p.stem]=len(ids)
assert splits=={'test':506,'train':2338,'val':414}
tr=lines(data/'annotations/train.jsonl')
val=lines(data/'annotations/val.jsonl')
assert sha(data/'annotations/val.jsonl')==manifest['validation_sha256']
assert read(base/'transfer/train_ids.json')==[r['dish_id'] for r in tr]
assert lines(base/'transfer/rgb_val.jsonl')==[dict(id=r['dish_id'],image=r['image']) for r in val]
st=read(base/'transfer/train_statistics.json')
tw=[weights(r['target']) for r in tr]
vocab=sorted({k for x in tw for k in x})
assert st['vocab']['tokens'][4:]==vocab==read(base/'fusion/protocol.json')['inputs']['vocabulary']
for j,values in enumerate([[w for x in tw for w in x.values()]]+[[r['target'][k] for r in tr] for k in fields]):
    for f,fn in [('mean',statistics.mean),('std',statistics.pstdev)]:
        logged=st['stats']['total_'+f][j-1] if j else st['stats']['weight_'+f]
        assert abs(fn(values)-logged)<0.0001
print('Splits, identifiers, RGB manifest, vocabulary and train-only statistics OK',splits,len(vocab))
ids=[r['dish_id'] for r in val]
gt=[r['target'] for r in val]
gold=[weights(r) for r in gt]
rows={r['arm']:r for r in table(mt/'results.csv')}
assert len(rows)==170 and rows.keys()==manifest['candidates'].keys()
summaries={}
stored={}
unique=set()
unique_rec=set()
empties=Counter()
for arm,info in manifest['candidates'].items():
    p=base/info['path']
    assert sha(p)==info['sha256'] and not info['missing_ids']
    unique.add(info['sha256'])
    rs=lines(p) if p.suffix=='.jsonl' else read(p)
    assert [r['id'] for r in rs]==ids,arm
    unique_rec.add(hashlib.sha256(json.dumps([r['record'] for r in rs],sort_keys=True).encode()).hexdigest())
    if arm.startswith('S'): stored[arm]=[r['record'] for r in rs]
    metrics_table=table(mt/'by_image'/(arm+'.csv'))
    checks=[]
    for i,(r,t,g,row) in enumerate(zip(rs,gt,gold,metrics_table,strict=True)):
        assert row['id']==ids[i] and int(row['i'])==i
        assert r.get('status','ok')=='ok' and not any(r.get(k) for k in ('failures','truncated','schema_errors','inference_error','invalid_total_fields'))
        rec=r['record']
        w=weights(rec)
        match=g.keys() & w.keys()
        union=g.keys() | w.keys()
        tp=len(match)
        fp=len(w)-tp
        fn=len(g)-tp
        q=dict(tp=tp,fp=fp,fn=fn,empty_record_rate=int(not w),name_macro_f1=2*tp/(len(g)+len(w)) if union else 1.,
               all_zero_record_rate=int(not any(w.values()) and not any(rec[k] for k in fields)),
               parse_failed=0,schema_failed=0,missing_predictions=0,inference_failed=0,truncation_rate=0,json_valid_rate=1,schema_valid_rate=1)
        for group,keys in [('matched',match),('union',union)]:
            diffs=[abs(w.get(k,0)-g.get(k,0)) for k in keys]
            k='weight_'+group
            q[k+'_n']=len(keys)
            q[k+'_sum_mae']=math.fsum(diffs)
            q[k+'_sum_mse']=math.fsum(d*d for d in diffs)
        for k,n in zip(fields,names):
            q[n+'_mae']=v=abs(rec[k]-t[k])
            q[n+'_mse']=v*v
        assert set(q)==set(row)-{'i','id'}
        for k,v in q.items(): eq(v,row[k],(arm,i,k))
        checks.append(q)
    sums={k:math.fsum(r[k] for r in checks) for k in checks[0]}
    a={k:(v/414 if k.endswith('_rate') or k.endswith('_mae') or k.endswith('_mse') or k=='name_macro_f1' else v) for k,v in sums.items() if '_sum_' not in k}
    tp,fp,fn=[sums[k] for k in ('tp','fp','fn')]
    a.update(name_micro_precision=tp/(tp+fp),name_micro_recall=tp/(tp+fn),name_micro_f1=2*tp/(2*tp+fp+fn),
             empty_records=sums['empty_record_rate'],truncated=0,all_zero_records=sums['all_zero_record_rate'],samples=414,prediction_coverage=1)
    empties[int(a['empty_records'])]+=1
    for key in ['weight_matched','weight_union']:
        for mode in ['mae','mse']: a[key+'_'+mode]=sums[key+'_sum_'+mode]/sums[key+'_n']
    assert set(a)==set(rows[arm])-{'arm','BLEU-4','METEOR','ROUGE-L','CIDEr-D'}
    for k,v in a.items(): eq(v,rows[arm][k],(arm,k))
    if arm.startswith(('T1_','T4_')) or arm in ['S0','S1','S3','A4_visual','V4_on2_avg','Enc_dual_avg','Enc_sig_avg']:
        summaries[arm]=np.array([[r[k] for k in ['tp','fp','fn','weight_union_sum_mae','weight_union_n','kcal_mae']] for r in checks])
print('Verified',len(rows)*414,'raw rows and',len(rows)*len(a),'structural values, unique file hashes',len(unique),'distinct record sets',len(unique_rec),'empty count histogram',dict(empties))
assert all([r[k] for k in fields]==[s[k] for k in fields]==[t[k] for k in fields] for r,s,t in zip(*(stored[k] for k in ('S0','S1','S2'))))
assert all(r['items']==s['items'] for r,s in zip(stored['S2'],stored['S3']))
for key in ['S3','S4_123']:
    old,new=stored[key],stored[key+'_rgb']
    print(key,'RGB records equal',sum(x==y for x,y in zip(old,new)),'changed sets',[uid for x,y,uid in zip(old,new,ids) if weights(x).keys()!=weights(y).keys()])
# Independent bootstrap of key comparisons from raw item statistics.
rng=np.random.default_rng(42)
starts=rng.integers(414,size=(5000,42))
ix=np.hstack([(starts[:,j:j+1]+np.arange(10))%414 for j in range(42)])[:,:414]
ci={(r['arm'],r['vs'],r['metric']):r for r in table(mt/'bootstrap.csv')}
def draw(a):
    if a.endswith('_mean'): return np.mean([draw(a[:-4]+s) for s in ('42','2027','3407')],axis=0)
    x=summaries[a]
    agg=np.vstack((x.sum(axis=0),*[x[s].sum(axis=1) for s in np.array_split(ix,25)]))
    tp,fp,fn,e,n,c=agg.T
    return np.asarray([2*tp/(2*tp+fp+fn),e/n,c/414])
for a,b in [('S3','S0'),('S1','S0'),('T4_mean','T1_mean'),('V4_on2_avg','A4_visual'),('Enc_dual_avg','Enc_sig_avg')]:
    for k,d in zip(('name_micro_f1','weight_union_mae','kcal_mae'),draw(a)-draw(b)):
        target=ci[a,b,k]
        values=[d[0],*np.quantile(d[1:],[.025,.975])]
        for name,v in zip(('delta','lo95','hi95'),values):eq(target[name],v,(a,b,k))
        print(a,b,k,*(round(float(x),7) for x in values))
print('PASS')
