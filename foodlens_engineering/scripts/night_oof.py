"""Chain-separated out-of-fold (OOF) quantity calibration, with cached frozen Train features."""
from types import SimpleNamespace
from pathlib import Path
import os,json,sys
import numpy as np
import torch
from scripts.loop_quantity import fit,training_pairs
from scripts.loop_meal import inputs,normalize,target_stats
from scripts.rgb_nutrition import targets,support
from scripts.rgb_probe import train_rows
from scripts.loop_integrate import inputs as meal_inputs
from scripts.loop_records import mix
from scripts.ensemble import indexed,sha
from foodlens.schema import TOTAL_FIELDS,assemble
from foodlens.runtime import write_json,write_jsonl


def folds(n,edges):
    linked=np.zeros(n,dtype=bool)
    for a,b in edges:
        assert b==a+1
        linked[b]=True
    group=np.cumsum(~linked)-1
    assignment=np.random.default_rng(42).permutation(group.max()+1)%5
    fold=assignment[group]
    assert all(fold[a]==fold[b] for a,b in edges)
    return group,fold


def train(out,x,data,pack):
    parent=out/'oof'
    parent.mkdir(exist_ok=True)
    args=SimpleNamespace(rgb=x/'locked-rgb',data=data,features=[x/'large'],device='cuda',
                         encoders=['dinov2','siglip2'],differences=True)
    (ids,_),arrays,hashes=inputs(args)
    assert hashes==json.loads((out/'quant-difference/protocol.json').read_text())['features']
    # Ignore the Val block completely while fitting both the OOF models and their calibration.
    train_cache=arrays[0]
    del arrays
    rows=train_rows(args,'nutrition',ids)
    edges=training_pairs(rows)
    assert len(edges)==1159 and len(ids)==2338
    group,fold=folds(len(ids),edges)
    cfg=json.loads((out/'configs/quant-difference.json').read_text())
    oof=np.full((len(rows),6),np.nan)
    splits=[]
    for k in range(5):
        tr=np.flatnonzero(fold!=k)
        hold=np.flatnonzero(fold==k)
        assert not set(group[tr]) & set(group[hold])
        pos={v:j for j,v in enumerate(tr)}
        edges_t=[(pos[a],pos[b]) for a,b in edges if a in pos]
        splits.append(dict(fold=k,train=len(tr),hold=len(hold),pairs=len(edges_t),held_chains=len(set(group[hold]))))
        print(splits[-1],flush=True)
        args.out=parent/f'fold-{k}'
        args.out.mkdir()
        blocks=[{name:tuple(a[ix] for a in v) for name,v in train_cache.items()} for ix in (tr,hold)]
        names,y=targets([rows[i] for i in tr],args.device)
        labels,_,target,stats=target_stats(y,len(names))
        pairs=torch.tensor(edges_t,device=args.device)
        vals=[]
        for kinds,seeds in [(args.encoders,cfg['seeds'][::2]),(['siglip2'],cfg['seeds'][1::2])]:
            norms,features=normalize(blocks,kinds,args.device)
            for s in seeds:
                qty,_=fit(args,cfg,s,kinds,norms,features,labels,target,stats[2:],pairs)
                vals.append(qty)
            del norms,features
        assert np.isnan(oof[hold]).all()
        oof[hold]=torch.stack(vals).mean(0).numpy()
        np.savez(args.out/'held.npz',index=hold,pred=oof[hold])
        write_json(args.out/'protocol.json',dict(config=cfg,features=hashes,train_index=tr.tolist(),
                   held_index=hold.tolist(),vocabulary=names,checkpoints={p.name:sha(p) for p in args.out.glob('*.pt')}))
        del blocks
        torch.cuda.empty_cache()
    assert np.isfinite(oof).all()
    truth=np.array([[r['target'][u] for u in TOTAL_FIELDS] for r in rows])
    bin_id=np.digitize(oof[:,5],[2.5,4.5])
    assert min(np.bincount(bin_id))>50
    fit_stats=[dict(bin=i,n=int((bin_id==i).sum()),observed_sum=truth[bin_id==i].sum(0).tolist(),
                    predicted_sum=oof[bin_id==i,:5].sum(0).tolist()) for i in range(3)]
    ratios=np.array([np.divide(a['observed_sum'],a['predicted_sum']) for a in fit_stats])
    assert np.isfinite(ratios).all()
    write_json(parent/'calibration.json',dict(folds=splits,train_sha256=sha(data/'annotations/train.jsonl'),
        stats=fit_stats,ratios=ratios.tolist(),fields=list(TOTAL_FIELDS),thresholds=[2.5,4.5]))
    np.savez_compressed(pack/'derived/oof_split.npz',chain=group,fold=fold)
    print(fit_stats,ratios)


def predict(out,x,old,prior):
    names,keys,sources,blocks,_,aux,_=meal_inputs(x,old,prior)
    base=indexed(out/'lists/base.jsonl')
    extra=indexed(out/'lists/threshold.jsonl')
    count=mix(blocks,[.15,.15,.30,.40])['count']
    assert keys==list(base)==list(extra)
    lookup={name:i for i,name in enumerate(names)}
    kept=[]
    for i,key in enumerate(keys):
        b=base[key]['record']
        candidates=extra[key]['record']['items']
        original={v['name'] for v in b['items']}
        votes=support([s[key] for s in sources])
        def keep(name):
            return name in original or (count[i]>=4.5 and
                   (aux['consensus'][i,lookup[name]]>=.30 or len(votes.get(name,[]))>=2))
        items=[v for v in candidates if keep(v['name'])]
        assert original<={v['name'] for v in items}
        kept.append(dict(base[key],record=dict(b,items=items)))
    write_jsonl(out/'lists/supported.jsonl',kept)
    p=json.loads((out/'quant-difference/quantities.json').read_text())
    assert p['ids']==keys
    c=json.loads((out/'oof/calibration.json').read_text())
    matrix=np.asarray(c['ratios'])[np.digitize(p['count'],c['thresholds'])]
    for name,mult in [('rawD',np.ones_like(matrix)),('calibrated',matrix)]:
        patched=[]
        for k,values in zip(keys,mult*np.array(p['totals']),strict=True):
            record=assemble(base[k]['record']['items'],[round(values[0]),*values[1:]])
            assert base[k]['record']['items']==record['items']
            patched.append(dict(base[k],record=record))
        write_jsonl(out/f'lists/{name}.jsonl',patched)


if __name__=='__main__':
    out,x,old,prior,data,pack=[Path(os.environ[k]) for k in ('OUT','X','L0','R','DATA','PACK')]
    if sys.argv[1]=='train':train(out,x,data,pack)
    elif sys.argv[1]=='predict':predict(out,x,old,prior)
    else:raise ValueError('unknown stage')
