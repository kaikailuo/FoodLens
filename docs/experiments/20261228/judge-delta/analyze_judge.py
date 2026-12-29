"""Verify and summarize an anonymized Judge replay, preserving both genuine and shared scores."""
import csv,json,hashlib,random
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr,rankdata
from check_table import check
if not __debug__: raise RuntimeError("Enable assertions")
here=Path(__file__).resolve().parent
base=here.parents[3]/'outputs/judge-and-delta-20261228-2244'
root=base/'judge'
repo=base.parents[1]
cap=repo/'outputs/caption-test-p14-20261228-2212'
def read(p): return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lines(p):return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines()]
def indexed(p,key):
    r=lines(p); d={x[key]:x for x in r}; assert len(d)==len(r)
    return d
def spearman(x,y):
    if not np.ptp(x) or not np.ptp(y):return float('nan')
    a=float(spearmanr(x,y).statistic)
    assert abs(np.corrcoef(rankdata(x),rankdata(y))[0,1]-a)<1e-10
    return a
def ci(a):
    return [float(x) for x in np.quantile(a,[.025,.975])]
assert __debug__
archive=read(repo/'docs/experiments/loop-test-20261223/judge-summary.json')
plan=read(root/'plan.json')
for evidence in (here/'judge').glob('*.json'):
    assert sha(evidence)==sha(root/evidence.name), evidence
assert sha(here/'run_judge.py') in plan['files'].values()
dims=plan['dimensions']
assert len(dims)==4 and set(dims)==set(archive['means']['full'])
assert plan['count']==60 and plan['old_changed']==14 and plan['seed']==42
lock=root/'locked.jsonl'
assert sha(lock)==archive['lock'] and sha(lock) in plan['files'].values()
pop=sorted([{'id':x['id'],'image':x['image']} for x in lines(repo/'data/caption_manifest.jsonl') if x['split']=='test'],key=lambda x:x['id'])
assert len(pop)==4938 and sorted(random.Random(42).sample(pop,60),key=lambda x:x['id'])==lines(lock)
images=indexed(lock,'id')
ids=sorted(images)
full_cap={}; reports={}; blind={}
for arm,idx in [('previous',9),('final',10)]:
    d=cap/f'node-{idx:02d}'; c=root/arm/'blind'
    prot=read(c/'protocol.json'); alias,=read(c/'private_mapping.json')
    assert prot['rubric']==archive['rubric'] and prot['locked_manifest_sha256']==sha(lock)
    assert sha(c/'candidates.jsonl')==prot['candidates_sha256']
    assert alias['predictions_sha256']==sha(d/'prediction.jsonl') and alias['predictions_sha256'] in plan['files'].values()
    full_cap[arm]=indexed(d/'prediction.jsonl','id')
    reports[arm]=read(d/'test.json')
    assert len(full_cap[arm])==reports[arm]['samples']==4938
    blind[arm]=indexed(c/'candidates.jsonl','image_id')
    assert set(blind[arm])==set(ids)
    for i,x in blind[arm].items():
        assert set(x)=={'image','image_id','candidate_id','caption','sample_id','status'}
        assert x['candidate_id']==alias['candidate_id'] and x['status']=='ready'
        assert x['image']==images[i]['image'] and x['caption']==full_cap[arm][i]['caption']
assert reports['previous']['protocol']==reports['final']['protocol']
assert sum(full_cap['previous'][k]['caption']!=full_cap['final'][k]['caption'] for k in full_cap['final'])==647
changed=[i for i in ids if blind['previous'][i]['caption']!=blind['final'][i]['caption']]
assert len(changed)==14
def verified(tag,scores,src,version):
    protocol=read(Path(str(scores)+'.protocol.json'))
    assert protocol['backend']['backend']=='local' and protocol['backend']['config']['revision']==archive['backend']['revision']
    assert protocol['rubric']==archive['rubric']
    assert sha(src)==protocol['candidates_sha256']
    if tag!='historical':
        seal=read(root/(tag+'-seal.json'))
        assert seal['plan']==sha(root/'plan.json') and seal['scores']==sha(scores) and seal['source']==sha(src)
    batch=indexed(scores,'image_id')
    assert set(batch)==set(indexed(src,'image_id')) and len(batch)==protocol['samples']
    for i,r in batch.items():
        q=blind[version][i]
        assert r['sample_id']==q['sample_id'] and r['candidate_id']==q['candidate_id']
        if r['status']=='ok':
            assert not r['details']['truncated'] and json.loads(r['raw'])==r['scores']
            assert set(r['scores'])==set(dims)
            for k in dims:
                s=r['scores'][k]
                assert type(s['score'])==int and 1<=s['score']<=5 and s['evidence'].strip()
    assert sum(r['status']=='ok' for r in batch.values())==protocol['successful']
    print(tag,'successful',protocol['successful'],'/',len(batch))
    return batch,protocol['backend']
final,config=verified('final',root/'final/scores.jsonl',root/'final/blind/candidates.jsonl','final')
prev=root/'previous'
old14,cfg2=verified('old_different',prev/'changed-scores.jsonl',prev/'changed-inputs.jsonl','previous')
past,cfg3=verified('historical',root/'historical/scores.jsonl',prev/'blind/candidates.jsonl','previous')
assert config==cfg2==cfg3
assert set(old14)==set(changed)
assert indexed(prev/'changed-inputs.jsonl','image_id')=={i:blind['previous'][i] for i in changed}
paired={i:old14[i] if i in changed else final[i] for i in ids}
def score(x,i,k):
    return x[i]['scores'][k]['score'] if x[i]['status']=='ok' else np.nan
def cider(x,i):return reports[x]['per_sample'][i]['CIDEr-D']
observations=[]
for i in ids:
    r={'image_id':i,'different':int(i in changed),'control_source':'rejudged' if i in changed else 'identical_shared','new_status':final[i]['status'],'old_status':paired[i]['status']}
    for arm in ['previous','final']:
        r[arm+'_caption']=blind[arm][i]['caption']
        r[arm+'_cider_d']=cider(arm,i)
    for label,batch in [('old_4090',past),('old_5090',paired),('new_5090',final)]:
        for dim in dims:r[label+'_'+dim]=score(batch,i,dim)
    observations.append(r)
check('judge_per_image.csv',observations)
summary=[]
for label,arm,batch in [('historical4090','previous',past),('paired5090','previous',paired),('final5090','final',final)]:
    keys=[i for i in ids if batch[i]['status']=='ok']
    cid=np.array([cider(arm,i) for i in keys])
    rng=np.random.default_rng(42)
    resample=rng.integers(0,len(keys),(5000,len(keys)))
    for k in dims:
        scores=np.array([score(batch,i,k) for i in keys])
        rho=spearman(cid,scores)
        if label=='historical4090':
            assert abs(np.mean(scores)-archive['means']['full'][k])<1e-10
            assert abs(rho-archive['cider_spearman']['full'][k])<1e-10
        lo,hi=ci(scores[resample].mean(1))
        summary.append(dict(series=label,dimension=k,n_valid=len(keys),total=len(ids),mean=scores.mean(),lo95=lo,hi95=hi,rho_cider_d=rho,mean_cider_d=cid.mean()))
        print(label,k,round(scores.mean(),5),round(rho,5))
check('judge_means.csv',summary)
changes=[]
for group,pool in [('locked60',ids),('different14',changed)]:
    use=[i for i in pool if final[i]['status']=='ok' and paired[i]['status']=='ok']
    ix=np.random.default_rng(42).integers(0,len(use),size=(5000,len(use)))
    for k in dims+['CIDEr-D']:
        def vector(batch,tag):
            return np.array([cider(tag,i) if k=='CIDEr-D' else score(batch,i,k) for i in use])
        y=vector(final,'final');x=vector(paired,'previous');v=y-x
        lo,hi=ci(v[ix].mean(1))
        changes.append(dict(subset=group,dimension=k,valid=len(use),total=len(pool),old=x.mean(),new=y.mean(),delta=v.mean(),lo95=lo,hi95=hi,improved=int((v>0).sum()),unchanged=int((v==0).sum()),declined=int((v<0).sum())))
        print(group,k,round(v.mean(),4),round(lo,4),round(hi,4),int((v>0).sum()),int((v==0).sum()),int((v<0).sum()))
check('judge_changes.csv',changes)
print('old archive vs 5090 old per dimension, n mismatches',[(d,sum(score(past,i,d)!=score(paired,i,d) for i in ids)) for d in dims])
