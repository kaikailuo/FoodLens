"""Reconstruct held-out predictions and local evidence from frozen RGB caches."""
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from scripts.ensemble import sha
from scripts.loop_meal import PortionNet, fit, inputs, normalize, predict
from scripts.loop_quantity import QuantityNet, estimate, training_pairs
from scripts.night_oof import folds
from scripts.rgb_nutrition import targets
from scripts.rgb_probe import train_rows
from foodlens.runtime import write_json


def read(p):
    return json.loads(p.read_text())


def indices(fold, group, k):
    tr, held = np.nonzero(fold != k)[0], np.nonzero(fold == k)[0]
    if not len(held) or not len(tr) or set(group[tr]) & set(group[held]):
        raise ValueError("empty or overlapping chain fold")
    return tr, held


@torch.inference_mode()
def evidence(blocks, y, n):
    # Center within each fit fold. Class and spatial-mean tokens receive equal weight.
    sims = []
    for kind in ('dinov2', 'siglip2'):
        a, b = [part[kind][0].cuda().float().mean(1) for part in blocks]
        for t,q in zip(a.chunk(2,-1), b.chunk(2,-1), strict=True):
            mu=t.mean(0)
            z=F.normalize(t-mu)
            sims.append(torch.cat((z,F.normalize(q-mu))) @ z.T)
    sim=torch.stack(sims).mean(0)
    train, test=sim.split([len(y),len(sim)-len(y)])
    def kernel(s):
        return .5*s+.5*torch.exp(2.5*(s-1))
    mat=kernel(train)+.15*torch.eye(len(y),device=y.device)
    ridge=kernel(test)@torch.linalg.solve(mat,y-y.mean(0)) + y.mean(0)
    near,loc=test.topk(24)
    votes=(y[loc,:n]*torch.softmax(near*14,1)[:,:,None]).sum(1)
    return dict(ridge=ridge[:,:n],numeric=ridge[:,-5:],votes=votes,nearest=near[:,0])


@torch.inference_mode()
def replay_quantity(ck, data):
    model=QuantityNet(ck['dims'],ck['prior'],ck['config']).cuda()
    model.load_state_dict(ck['parameters'])
    model.eval()
    center,scale=ck['targets']
    result=[]
    for x,grid in zip(data[0][1].split(64),data[1][1].split(64),strict=True):
        total,_,_,logits=estimate(model,x.flatten(0,1).float(),grid.flatten(0,1).float(),center,scale)
        result.append([v.unflatten(0,x.shape[:2]).mean(1).cpu()
                       for v in ((total*scale+center).clamp_min(0),logits.sigmoid())])
    return [torch.cat(part) for part in zip(*result,strict=True)]


def main(replay=False):
    out,old,x,root,p1=[Path(os.environ[k]) for k in ('OUT','OLD','X','DATA','P1')]
    args=SimpleNamespace(rgb=x/'locked-rgb',data=root,features=[x/'large'],device='cuda',encoders=['dinov2','siglip2'])
    cfg=read(out/'configs/meal.json')
    assert cfg==read(Path(os.environ['L0'])/'meal-original/protocol.json')['config']
    verify=read(p1/'inputs_outputs.json')
    (ids,qids),blocks,hashes=inputs(args)
    assert hashes==read(old/'quant-difference/protocol.json')['features']
    assert len(ids)==2338 and len(qids)==414 and not set(ids)&set(qids)
    rows=train_rows(args,'nutrition',ids)
    assert all(r['split']=='train' for r in rows)
    group,fold=folds(len(ids),training_pairs(rows))
    locked=np.load(p1/'derived/oof_split.npz')
    np.testing.assert_array_equal(locked['chain'],group)
    np.testing.assert_array_equal(locked['fold'],fold)
    print('RGB-only caches verified',len(ids),len(qids),hashes,flush=True)
    for k in range(6):
        start=time.monotonic()
        a=out/'folds'/str(k)
        if not replay and (a/'protocol.json').is_file():
            meta=read(a/'protocol.json')
            assert meta['config']==cfg and meta['features']==hashes
            for f,h in meta['files'].items():assert sha(a/f)==h
            print('completed fold',k,'verified',flush=True)
            continue
        if k<5:
            tr,held=indices(fold,group,k)
            source=old/f'oof/fold-{k}'
            prior=read(source/'protocol.json')
            assert prior['train_index']==tr.tolist() and prior['held_index']==held.tolist()
            rgb=[{name:tuple(z[j] for z in pair) for name,pair in blocks[0].items()} for j in (tr,held)]
            saved=np.load(source/'held.npz')
            np.testing.assert_array_equal(saved['index'],held)
            target=saved['pred']
        else:
            tr,held=np.arange(len(ids)),np.arange(len(qids))
            source=old/'quant-difference'
            prior=read(source/'protocol.json')
            rgb=blocks
            vals=read(source/'quantities.json')
            assert vals['ids']==qids
            target=np.column_stack((vals['totals'],vals['count']))
        assert prior['features']==hashes
        names,y=targets([rows[i] for i in tr],'cuda')
        assert names==prior['vocabulary']
        n=len(names)
        print('fold',k,'fit',len(tr),'hold',len(held),'vocab',n,flush=True)
        features=evidence(rgb,y,n)
        features.update(prior=y[:,:n].mean(0),mean_g=y[:,n:2*n].sum(0)/y[:,:n].sum(0).clamp_min(1))
        args.out=a
        if replay:
            meta=read(a/'protocol.json')
            assert meta['config']==cfg and meta['features']==hashes
            for f,h in meta['files'].items():assert sha(a/f)==h
        else:
            a.mkdir(exist_ok=False)
        qpred,mpred=[],[]
        torch.cuda.reset_peak_memory_stats()
        for kinds,pos in [(args.encoders,0),(['siglip2'],1)]:
            stats,data=normalize(rgb,kinds,'cuda')
            for s in prior['config']['seeds'][pos::2]:
                path=source/f'seed-{s}.pt'
                assert sha(path)==prior['checkpoints'][path.name]==verify['OUT/'+str(path.relative_to(old))]['sha256']
                ck=torch.load(path,map_location='cuda',weights_only=True)
                assert ck['kinds']==kinds and ck['differences'] and ck['seed']==s
                for r,t in zip(ck['stats'],stats,strict=True):
                    for u,v in zip(r,t,strict=True):torch.testing.assert_close(u,v,rtol=0,atol=0)
                qpred.append(replay_quantity(ck,data))
            for s in cfg['seeds'][pos::2]:
                if replay:
                    m=torch.load(a/f'seed-{s}.pt',map_location='cuda',weights_only=True)
                    assert m['names']==names and m['kinds']==kinds and m['seed']==s
                    model=PortionNet(*m['dimensions'],m['prevalence'],m['config']).cuda()
                    model.load_state_dict(m['parameters'])
                    mpred.append(predict(model,data[0][1],data[1][1],m['target_stats']))
                else:
                    mpred.append(fit(args,cfg,y,names,kinds,s,data,stats))
            del stats,data
        features['quantity'],features['qprob']=[torch.stack(t).mean(0) for t in zip(*qpred,strict=True)]
        features['prob'],features['mass'],features['meal']=[torch.stack(t).mean(0) for t in zip(*mpred,strict=True)]
        values={key:v.cpu().numpy() for key,v in features.items()}
        assert all(np.isfinite(v).all() for v in values.values())
        diff=float(np.max(np.abs(values['quantity']-target)))
        assert diff<.0001,diff
        if replay:
            with np.load(a/'pred.npz') as orig:
                for label,val in values.items():np.testing.assert_allclose(val,orig[label],rtol=1e-6,atol=2e-6)
        else:
            np.savez_compressed(a/'pred.npz',**values)
            write_json(a/'protocol.json',dict(fold=k,split='Train held' if k<5 else 'Val',train_n=len(tr),n=len(held),
                    config=cfg,features=hashes,prior_sha=sha(source/'protocol.json'),train_indices=tr.tolist(),
                    indices=held.tolist(),names=names,files={f.name:sha(f) for f in sorted(a.iterdir())},
                    seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),quantity_max_diff=diff))
        print('DONE',k,'quant max diff',diff,'mem',torch.cuda.max_memory_allocated(),'seconds',time.monotonic()-start,flush=True)
        del rgb,mpred,qpred
        torch.cuda.empty_cache()


if __name__=='__main__':
    main('--replay' in sys.argv)
