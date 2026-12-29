"""Read-only audit of predictions, metric logs and paired CIDEr-D contrasts. Python 3.11+, NumPy."""
from pathlib import Path
import csv, json, hashlib, sys, math, statistics
import numpy as np
here=Path(__file__).resolve().parent
O=here.parents[4]/'outputs/caption-beam-ablation-20261228-2236'
sys.dont_write_bytecode=True
sys.path.insert(0,str(O.parent.parent/'foodlens_engineering'))
from foodlens.ensemble import repeated_trigram
OLD=O.parent/'caption-test-p14-20261228-2212'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def predictions(p): return [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines()]
def csvout(name,rows):
    with (here/name).open(encoding='utf-8-sig',newline='') as f:
        assert list(csv.reader(f)) == [list(map(str,row)) for row in rows],name
def repeated_ids(r):
    x=[t for t in r['raw_token_ids'] if t not in [0,1,2]]
    g=list(zip(x,x[1:],x[2:]))
    return len(set(g))<len(g)
if not __debug__:raise ValueError('Run with assertions')
for line in (O/'SHA256SUMS').read_text().splitlines():
    digest,name=line.split('  ',1)
    assert sha(O/name)==digest,name
for filename in ('plan.json','sealed.json','ablate.py'):
    assert sha(here/filename)==sha(O/filename),filename
plan=read(O/'plan.json')
sealed=read(O/'sealed.json')
assert sha(O/'plan.json')==sealed['plan'] and plan['prior_plan']==sha(OLD/'plan.json')
assert plan['split']=='test' and plan['n']==4938 and not plan['category_hint'] and plan['length_penalty']==.85
assert plan['protocol']==read(OLD/'node-04/protocol.json')
assert plan['git']==read(OLD/'plan.json')['git']
assert sha(O/'D/beam-0.jsonl')==sha(OLD/'node-04/prediction.jsonl')
assert read(O/'D/test.json')==read(OLD/'node-04/test.json')
ids=[r['id'] for r in predictions(OLD/'node-04/prediction.jsonl')]
assert len(ids)==len(set(ids))==4938
metrics=plan['metrics']
arms={}
scores={}
report=[['组别','搜索方式','束宽','重复三元组抑制','测试图数',*metrics,'含重复三元组的描述数','截断数','推理失败数','缺失数']]
for a,(width,block) in zip('ABCD',[(1,False),(1,True),(5,False),(5,True)]):
    d=O/a
    assert read(d/'protocol.json')==dict(plan['protocol'],beams=width)
    seal=read(d/'seal.json')
    assert seal['settings']==dict(width=width,no_repeat_trigram=block)
    assert seal['prediction']==sha(d/'beam-0.jsonl') and seal['protocol']==sha(d/'protocol.json')
    assert sha(d/'seal.json')==sealed['seals'][a] and seal['plan']==sealed['plan']
    verify=read(d/'verified.json')
    assert verify['sealed']==sha(O/'sealed.json') and verify['result']==sha(d/'test.json')
    r=read(d/'test.json')
    assert r['protocol']==read(OLD/'node-04/test.json')['protocol']
    pred=predictions(d/'beam-0.jsonl')
    assert [t['id'] for t in pred]==ids and set(r['per_sample'])==set(ids) and r['samples']==len(ids)
    assert not r['missing'] and not r['prediction_extras']
    assert sum(t.get('status','ok')!='ok' for t in pred)==r['failed']
    tr=sum(bool(t['truncated']) for t in pred)
    assert tr==r['truncated']
    rep=sum(repeated_trigram(t['caption']) for t in pred)
    raw_rep=sum(repeated_ids(t) for t in pred)
    if block: assert raw_rep==0
    arms[a]=dict(**seal['settings'],scores=r['scores'],repeated=rep,repeated_token_ids=raw_rep,truncated=tr,
                 missing=r['missing'],failed=r['failed'],elapsed=seal['elapsed_sec'])
    scores[a]=np.array([r['per_sample'][k]['CIDEr-D'] for k in ids])
    assert math.isclose(scores[a].mean(),r['scores']['CIDEr-D'],abs_tol=1e-13,rel_tol=0)
    report.append([a,'贪心解码' if width==1 else '束搜索',width,'开启' if block else '关闭',len(ids),
                   *[f"{r['scores'][m]:.5f}" for m in metrics],rep,tr,r['failed'],r['missing']])
    print(report[-1],'raw repeats',raw_rep)
csvout('metrics.csv',report)
patterns={'B-A':[-1,1,0,0],'D-C':[0,0,-1,1],'C-A':[-1,0,1,0],'D-B':[0,-1,0,1],'D-A':[-1,0,0,1],'D-C-B+A':[1,-1,-1,1]}
assert list(patterns)==plan['preregistered_contrasts']
names=['贪心解码下开启抑制','束宽 5 下开启抑制','关闭抑制时改用束宽 5','开启抑制时改用束宽 5','同时启用束宽 5 和抑制','交互项']
paired=np.stack(list(scores.values()),axis=1)@np.array(list(patterns.values())).T
rng=np.random.default_rng(42)
dist=np.empty((5000,len(patterns)))
for start in range(0,5000,100):
    ix=rng.integers(len(ids),size=(100,len(ids)))
    dist[start:start+100]=np.stack([np.bincount(row,minlength=len(ids)) for row in ix]).astype(float)@paired/len(ids)
summary=[['对比','变化','CIDEr-D 差值','95% 区间下限','95% 区间上限','升分图数','降分图数','持平图数']]
contrasts={}
for j,(key,name) in enumerate(zip(patterns,names)):
    x=paired[:,j]
    low,high=np.quantile(dist[:,j],[.025,.975])
    counts=[int((x>1e-12).sum()),int((x< -1e-12).sum()),int((abs(x)<=1e-12).sum())] if j<5 else []
    contrasts[key]=dict(delta=float(x.mean()),interval=[float(low),float(high)],counts=counts)
    summary.append([key,name,*[f'{v:+.5f}' for v in [x.mean(),low,high]],*counts])
    print(summary[-1])
csvout('contrasts.csv',summary)
base=read(OLD/'node-03/test.json')['scores']['CIDEr-D']
greedy=arms['A']['scores']['CIDEr-D']
final=arms['D']['scores']['CIDEr-D']
totals=dict(previous=base,greedy=greedy,deployed=final,gap_total=final-base,gap_pre_decode=greedy-base,
            gap_decode=final-greedy)
print(totals)
stored=read(here/'analysis.json')
assert stored['arms']==arms and stored['n']==len(ids)
for key, row in contrasts.items():
    expected=stored['contrasts'][key]
    assert row['counts']==expected['counts']
    for name in ('delta','interval'):
        np.testing.assert_allclose(row[name],expected[name],rtol=0,atol=1e-12)
for key, value in totals.items():
    assert math.isclose(value,stored['comparison'][key],abs_tol=1e-12)
print('PASS 4 arms and 6 paired contrasts')
