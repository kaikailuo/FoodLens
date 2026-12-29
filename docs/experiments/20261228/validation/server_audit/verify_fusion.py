"""Read-only. Run from the verified AutoDL FoodLens engineering directory with python -B."""
from pathlib import Path
import json,math,numpy as np, statistics as st
from collections import defaultdict
from scripts.loop_integrate import inputs
from foodlens.schema import validate_record, canonical_items, strict_loads
root=Path('artifacts/supplement-20261228-120919/fusion')
meta=json.loads((root/'protocol.json').read_text())
boost=Path('../../FoodLens-boost-20261223/foodlens_engineering/artifacts')
old=Path('../../FoodLens-sync-20261222/foodlens_engineering/artifacts/all-4090-20261223-1233')
names,ids,src,groups,q,_,fingerprints=inputs(boost/'rgb-20261223',boost/'loop-20261223',old)
assert fingerprints==meta['inputs']['sha256']
assert [k['id'] for k in map(json.loads,(root.parent/'transfer/rgb_val.jsonl').read_text().splitlines())]==ids
print('inputs',len(ids),len(names),[list(g) for g in groups],flush=True)
fixed=.175*groups[0]['totals']+.175*groups[1]['totals']+.65*q['totals']
sources={}
errs=[]
for x,rows in zip('CDEFH',src):
 votes=[]
 for i in ids:
  r=rows[i]
  if r.get('status','ok')!='ok' or r.get('truncated') or r.get('inference_error'):
   votes.append({})
   errs.append((x,i))
   continue
  rec=strict_loads(r['raw']) if 'raw' in r else r['record']
  assert not validate_record(rec)
  votes.append({u['name']:u['weight_g'] for u in canonical_items(rec['items'])})
 sources[x]=votes
print('nonvoting',errs,flush=True)
combs='1 2 3 4 12 34 123 124 134 234 1234 13 14 23 24'.split()
def get(a):
 if a.startswith('S'):
  return ('1234' if a in ['S0','S1'] else '4'),('CDEFH' if a=='S0' else ''),True,True,True
 if a.startswith('A'):
  k,m=a.split('_')
  return combs[int(k[1:])-1],('CDEFH' if m in ['system','five'] else ''),m in ['visual','system'],True,True
 v,k,*tail=a.split('_')
 subset={'B0':'','B1':'H','B3':'CDEF','B5':'CDEFH','C0':'','C1':'CDEFH','C2':'CDEFH','C3':'CDEFH'}
 gen=(tail[0]+('H' if k=='B4' else '')) if k in ('B2','B4') else subset[k]
 return '4' if v=='V4' else '1234',gen,True,k!='C2',k!='C1'
diff=defaultdict(list)
for a,s in meta['candidates'].items():
 v,gen,keep,vote,portion=get(a)
 assert v==s['visual'] and gen==s['sources']
 den=5 if a.endswith('_div5') else len(gen)
 assert den==s['denominator']
 w0=[w if str(j) in v else 0 for j,w in enumerate([.15,.15,.3,.4],1)]
 w=[x/sum(w0) for x in w0]
 assert w==s['weights']
 def mix(k):
  sel=[(p,g[k]) for p,g in zip(w,groups) if p and k in g]
  if sel: return sum(p*z for p,z in sel)/sum(p for p,z in sel)
 p,m,c=map(mix,['presence','mass','count'])
 totals=q['totals'] if a=='S3' else fixed
 records=list(map(json.loads,(root/'predictions'/f'{a}.jsonl').read_text().splitlines()))
 for i,r in enumerate(records):
  assert r['id']==ids[i]
  support=defaultdict(list)
  for x in gen:
   for name,amt in sources[x][i].items(): support[name].append(amt)
  f={k:len(z)/den for k,z in support.items()}
  score=.92*p[i]+.08*np.array([f.get(k,0.) for k in names]) if gen and vote else p[i]
  n=int((score>=.18).sum())
  if keep: n=max(n,1,round(.75*(max(1.,c[i]) if c is not None else sum(p[i]))))
  active=np.argsort(-score,kind='stable')[:n]
  item={}
  for j in active:
   name=names[j]; est=m[i,j]
   if portion and name in f:
    ratio=.20*f[name]; est=(1-ratio)*est+ratio*st.median(support[name])
   item[name]=round(max(.1,float(est*(1-.45*(1-score[j])))),1)
  t=totals[i]
  nums=[float(round(t[0]))]+[round(float(x),1) for x in t[1:]]
  rec=r['record']
  if item!={u['name']:u['weight_g'] for u in rec['items']} or nums!=[rec[k] for k in ('total_weight_g','total_calories_kcal','protein_g','fat_g','carbohydrate_g')]:diff[a].append(i)
print('checked',len(meta['candidates'])*len(ids),'different',len(diff),str(dict(diff))[:500],flush=True)
assert not diff
