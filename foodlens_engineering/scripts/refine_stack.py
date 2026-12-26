"""OOF-only post-fitting and separate inference. No validation truth is opened."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
from foodlens.runtime import write_json,write_jsonl
from foodlens.schema import TOTAL_FIELDS,assemble,validate_record
from scripts.ensemble import sha,indexed
from scripts.loop_integrate import inputs
from scripts.loop_records import mix
from scripts.refine_folds import read
from scripts.rgb_nutrition import support,targets
from scripts.rgb_probe import train_rows


def load_fold(out,k):
    folder=out/f'folds/{k}'
    proto=read(folder/'protocol.json')
    assert proto['fold']==k and (proto['split']=='Val')==(k==5)
    path=folder/'pred.npz'
    assert sha(path)==proto['files'][path.name]
    with np.load(path) as f:d={key:np.array(f[key],dtype=float) for key in f.files}
    assert all(np.isfinite(v).all() for v in d.values())
    return proto,d


def item_features(d):
    p=d['prob']
    q=d['qprob']
    count=(d['meal'][:,5:6]+d['quantity'][:,5:6])/2
    rank=np.argsort(np.argsort(-p,axis=1,kind='stable'),axis=1,kind='stable')+1
    lp,lq=[logit(x.clip(1e-5,1-1e-5)) for x in (p,q)]
    ratio=d['mass']/np.maximum(d['mean_g'],5)
    return np.stack(np.broadcast_arrays(lp,lq,p,q,d['ridge'],d['votes'],np.sqrt(d['votes']),
        np.log(d['prior']+.001),np.log1p(rank),np.minimum(rank,15)-count,count,
        ratio.clip(0,3),np.log1p(d['mass']),d['nearest'][:,None],
        (lp-lq).clip(-5,5)**2,p*count,q*count,np.maximum(d['ridge'],0)),axis=-1)


def fit_logistic(x,y,penalty):
    mu=x.mean(0)
    sd=x.std(0).clip(.05)
    z=np.column_stack([np.ones(len(x)),((x-mu)/sd).clip(-10,10)])
    def loss(w):
        a=z@w
        diff=expit(a)-y
        reg=w.copy()
        reg[0]=0.
        return np.logaddexp(0,a).sum()-a@y+.5*penalty*(reg@reg),z.T@diff+penalty*reg
    w0=np.zeros(z.shape[1])
    w0[0]=logit(y.mean())
    r=minimize(loss,w0,jac=True,method='L-BFGS-B',options={'ftol':1e-11,'maxiter':500})
    if not r.success:raise RuntimeError(r.message)
    return dict(item_mu=mu,item_sd=sd,item_w=r.x)


def probability(x,params):
    return expit(((x-params['item_mu'])/params['item_sd']).clip(-10,10)@params['item_w'][1:]+params['item_w'][0])


def total_features(d,p):
    qty,meal=d['quantity'],d['meal']
    g=d['mass']
    weighted=np.stack([(g*p).sum(1),(g*d['prob']).sum(1),(d['mean_g']*p).sum(1),
        (p*p).sum(1),p.sum(1),(p*(1-p)).sum(1),p.max(1),d['nearest']],1)
    macro=4*qty[:,2]+9*qty[:,3]+4*qty[:,4]
    return np.column_stack([qty,meal,d['numeric'],weighted,macro-qty[:,1],
            qty[:,1]/qty[:,0].clip(50),qty[:,0]/qty[:,5].clip(1),
            np.log1p(qty[:,:5]),np.minimum(qty[:,5],4.5),np.maximum(qty[:,1]-400,0)])


def residual_fit(x,y,lam):
    mu=x.mean(0)
    sd=x.std(0).clip(.01)
    z=np.column_stack([np.ones(len(x)),((x-mu)/sd).clip(-5,5)])
    pen=lam*np.eye(z.shape[1])
    pen[0,0]=0
    least=np.linalg.solve(z.T@z+pen,z.T@y)
    robust=least.copy()
    widths=1.345*np.median(abs(y-np.median(y,axis=0)),axis=0).clip(1)*1.4826
    for j in range(y.shape[1]):
        for _ in range(15):
            w=np.minimum(1,widths[j]/abs(y[:,j]-z@robust[:,j]).clip(1e-6))
            robust[:,j]=np.linalg.solve((z.T*w)@z+pen,(z.T*w)@y[:,j])
    return dict(total_mu=mu,total_sd=sd,total_w=.5*(robust+least))


def correction(x,params):
    return np.column_stack([np.ones(len(x)),((x-params['total_mu'])/params['total_sd']).clip(-5,5)])@params['total_w']


def keep(scores,threshold):
    if not np.isfinite(scores).all() or not 0<threshold<1: raise ValueError('invalid probability or cutoff')
    selected=scores>=threshold
    selected[np.arange(len(scores)),scores.argmax(1)]=True
    return selected


def fit(out,x,data,config):
    trainids=list(indexed(x/'locked-rgb/nutrition-train.jsonl'))
    labels=train_rows(SimpleNamespace(rgb=x/'locked-rgb',data=data),'nutrition',trainids)
    names,y=targets(labels,'cpu')
    y=y.numpy()
    assert y.shape==(2338,307)
    batches=[]
    seen=np.zeros(len(y),dtype=int)
    for k in range(5):
        proto,d=load_fold(out,k)
        hold=np.array(proto['indices'])
        assert not set(hold)&set(proto['train_indices'])
        seen[hold]+=1
        cols=[names.index(n) for n in proto['names']]
        batches.append((hold,d,item_features(d),y[hold][:,cols],y[hold][:,np.array(cols)+len(names)]))
    assert np.all(seen==1)
    item_x=np.vstack([a.reshape(-1,a.shape[-1]) for _,_,a,_,_ in batches])
    item_y=np.concatenate([v.flatten() for _,_,_,v,_ in batches]).astype(float)
    params=fit_logistic(item_x,item_y,config['list']['l2'])
    a,b,step=config['list']['threshold_grid']
    cutoffs=np.arange(a,b+1e-8,step)
    tp=np.zeros(len(cutoffs))
    count=np.zeros_like(tp)
    amount=[]
    numeric=[]
    res=[]
    for hold,d,z,t,grams in batches:
        p=probability(z,params)
        for j,cut in enumerate(cutoffs):
            mask=keep(p,cut)
            tp[j]+=(t*mask).sum()
            count[j]+=mask.sum()
        ok=(t>0)&(d['mass']>=2)
        expected=d['mass']*(.55+.45*d['prob'])
        amount.append(np.stack([p[ok],grams[ok]/expected[ok].clip(2)],1))
        numeric.append(total_features(d,p))
        res.append(y[hold,-5:]-d['quantity'][:,:5])
    positive=y[:,:len(names)].sum()
    f1=2*tp/(positive+count)
    idx=max(range(len(cutoffs)),key=lambda i:(f1[i],cutoffs[i]))
    params['threshold']=np.array(cutoffs[idx])
    arr=np.vstack(amount)
    params['bins']=np.array([.35,.55,.75,.90])
    group=np.digitize(arr[:,0],params['bins'])
    factors=[]
    for j in range(5):
        ratios=arr[group==j,1]
        assert len(ratios)>25
        factors.append(np.median(ratios).clip(.60,1.25))
    params['factors']=np.asarray(factors)
    params.update(residual_fit(np.vstack(numeric),np.vstack(res),config['total']['ridge']))
    np.savez(out/'decision.npz',**params)
    write_json(out/'fit.json',dict(split='Train',n=len(y),valid_oof=int(seen.sum()),
         held_vocabulary_misses=int(positive-item_y.sum()),threshold=float(cutoffs[idx]),factors=factors,
         bins=params['bins'].tolist(),support=np.bincount(group).tolist(),
         config_sha=sha(out/'configs/variants.json'),model_sha=sha(out/'decision.npz'),
         train_sha=sha(data/'annotations/train.jsonl'),source_protos=[sha(out/f'folds/{k}/protocol.json') for k in range(5)]))
    print('Train only, OOF covered',len(y),'cutoff',cutoffs[idx],'portion ratios',factors,flush=True)


def lists(p,base_ids,raw,votes,count,cut):
    base_ids=set(base_ids)
    all_ids=set(np.flatnonzero(keep(p[None,:],cut)[0]))
    if count<4.5:return base_ids,base_ids,all_ids
    order=np.argsort(-(.55*raw+.45*p),kind='stable')
    swap=set(order[:len(base_ids)])
    rescue=set(base_ids)
    for j in np.argsort(-p,kind='stable'):
        if j not in base_ids and p[j]>=.50 and votes[j]:
            rescue.add(j)
            break
    return swap,rescue,all_ids


def infer(out,x,old,l0,r,dest):
    fitinfo=read(out/'fit.json')
    assert fitinfo['model_sha']==sha(out/'decision.npz') and fitinfo['config_sha']==sha(out/'configs/variants.json')
    params=np.load(out/'decision.npz')
    meta,d=load_fold(out,5)
    names,ids,sources,blocks,quant,aux,hashes=inputs(x,l0,r)
    assert names==meta['names'] and len(ids)==414 and meta['indices']==list(range(414))
    base=indexed(old/'lists/base.jsonl')
    assert ids==list(base) and sha(old/'lists/base.jsonl')=='2f99785095af18271d6b9f3457c9e0a5252c5bcb76d4c68366825910eaf60cda'
    main=mix(blocks,[.15,.15,.30,.40])
    p=probability(item_features(d),params)
    corrected=(d['quantity'][:,:5]+correction(total_features(d,p),params)).clip(0)
    lookup={name:j for j,name in enumerate(names)}
    results={name:[] for name in ['swap','rescue','stack','portion','residual']}
    for i,key in enumerate(ids):
        record=base[key]['record']
        originals={lookup[item['name']]:item['weight_g'] for item in record['items']}
        evidence=support([q[key] for q in sources])
        vote=np.array([len(evidence[n]) if n in evidence else 0 for n in names])
        raw=.92*main['presence'][i]+.08*vote/len(sources)
        sets=lists(p[i],originals,raw,(vote>=1)|(d['qprob'][i]>=.20),main['count'][i],float(params['threshold']))
        for tag,selection in zip(['swap','rescue','stack','portion','residual'],[*sets,originals,originals],strict=True):
            items=[]
            for j in sorted(selection):
                mass=originals.get(j,max(.1,main['mass'][i,j]*(.55+.45*raw[j])))
                if tag=='portion':
                    mass=max(.1,mass*params['factors'][np.digitize(p[i,j],params['bins'])])
                items.append(dict(name=names[j],weight_g=mass))
            totals=[record[f] for f in TOTAL_FIELDS]
            if tag=='residual':totals=[round(corrected[i,0]),*corrected[i,1:]]
            obj=assemble(items,totals)
            assert not validate_record(obj) and obj['items']
            if tag=='residual':assert obj['items']==record['items']
            else:assert all(obj[f]==record[f] for f in TOTAL_FIELDS)
            results[tag].append(dict(id=key,record=obj,status='ok'))
    for tag,records in results.items():
        write_jsonl(dest/f'{tag}.jsonl',records)
        print(tag,sha(dest/f'{tag}.jsonl'),'changed records',sum(a!=b for a,b in zip(records,base.values(),strict=True)))
    np.save(dest/'corrected.npy',corrected)


def combine(out,old,dest):
    base=indexed(old/'lists/base.jsonl')
    values={}
    for tag in ['direct','density']:
        meta=read(out/tag/'protocol.json')
        path=out/tag/'pred.npy'
        assert list(base)==meta['ids'] and sha(path)==meta['predictions_sha']
        values[tag]=np.load(path).astype(float).mean(0)
    values['blend']=.5*values['density']+.5*np.load(dest/'corrected.npy')
    for tag,nums in values.items():
        records=[]
        for b,t in zip(base.values(),nums,strict=True):
            obj=assemble(b['record']['items'],[round(t[0]),*t[1:]])
            assert obj['items']==b['record']['items']
            records.append(dict(b,record=obj))
        write_jsonl(dest/f'{tag}.jsonl',records)
        print(tag,len(records),sha(dest/f'{tag}.jsonl'))


if __name__=='__main__':
    out,x,old,l0,r,data=[Path(os.environ[k]) for k in ('OUT','X','OLD','L0','R','DATA')]
    dest=out/('replay' if '--replay' in sys.argv else 'lists')
    dest.mkdir(exist_ok=True)
    for action in sys.argv[1:]:
        if action=='fit':fit(out,x,data,read(out/'configs/variants.json'))
        if action=='infer':infer(out,x,old,l0,r,dest)
        if action=='combine':combine(out,old,dest)
