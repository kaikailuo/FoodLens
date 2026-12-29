"""Matched auxiliary regressions of absolute nutrients or nutrients per 100g."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import os
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scripts.ensemble import sha
from scripts.loop_meal import PortionNet, inputs, normalize, target_stats
from scripts.refine_folds import read
from scripts.rgb_probe import train_rows
from scripts.rgb_nutrition import targets
from foodlens.runtime import write_json


def auxiliary(nutrition, density):
    if not torch.isfinite(nutrition).all() or torch.any(nutrition[:,0]<=0):
        raise ValueError('training weights must be finite and positive')
    values=nutrition[:,1:5]
    return values*100/nutrition[:,:1] if density else values


def physical(values, extra, density):
    # values: unstandardized grams, 4 nutrients and count. extra: four unstandardized outputs.
    w=values[:,:1].clamp_min(0)
    aux=extra*w/100 if density else extra
    return torch.cat((w,(values[:,1:5]+aux).clamp_min(0)*.5),1)


def fingerprint(model):
    h=hashlib.sha256()
    for key,v in sorted(model.state_dict().items()):
        h.update(key.encode())
        h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()


def net(dims,prior,cfg):
    model=PortionNet(*dims,prior,cfg)
    model.quantity[-1]=nn.Linear(model.quantity[-1].in_features,10)
    return model.cuda()


@torch.inference_mode()
def forward(model, data, center, std, mu, sigma, density):
    model.eval()
    preds=[]
    for a,b in zip(data[0][1].split(64),data[1][1].split(64),strict=True):
        vals=model(a.flatten(0,1).float(),b.flatten(0,1).float())[2]
        raw=vals[:,:6]*std+center
        extra=vals[:,6:]*sigma+mu
        preds.append(physical(raw,extra,density).unflatten(0,a.shape[:2]).mean(1).cpu())
    return torch.cat(preds)


def train(data,stats,y,n,cfg,seed,kinds,root,density):
    labels,grams,quant,tstats=target_stats(y,n)
    center,std=tstats[2:]
    extra=auxiliary(y[:,-5:],density)
    mu,sigma=extra.mean(0),extra.std(0).clamp_min(.01)
    aux=(extra-mu)/sigma
    torch.manual_seed(seed)
    x,g=data[0][0],data[1][0]
    dims=x.size(-1),g.size(-1)
    model=net(dims,labels.mean(0),cfg)
    init=fingerprint(model)
    optim=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['decay'])
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optim,cfg['epochs'],eta_min=.00004)
    start=time.monotonic()
    trace=[]
    idx_hash=hashlib.sha256()
    for epoch in range(1,cfg['epochs']+1):
        losses=[]
        model.train()
        perm=torch.randperm(len(x),device='cuda')
        views=torch.randint(x.size(1),perm.shape,device='cuda')
        idx_hash.update(torch.stack((perm,views)).cpu().numpy().tobytes())
        for i,v in zip(perm.split(cfg['batch']),views.split(cfg['batch']),strict=True):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits,mass,val=model(x[i,v].float(),g[i,v].float())
            sel=labels[i]
            cls=F.binary_cross_entropy_with_logits(logits,sel,reduction='none').sum(1).mean()
            portion=(F.smooth_l1_loss(mass,grams[i],reduction='none')*sel).sum()/sel.sum().clamp_min(1)
            def numeric(a,b):
                return .5*F.mse_loss(a,b)+.5*F.smooth_l1_loss(a,b,beta=.4)
            reg=numeric(val[:,:6],quant[i])+.5*numeric(val[:,6:],aux[i])
            recon=physical(val[:,:6]*std+center,val[:,6:]*sigma+mu,density)
            reg+=.5*numeric((recon-center[:5])/std[:5],quant[i,:5])
            loss=cls+cfg['portion_weight']*portion+cfg['numeric_weight']*reg
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),4.,error_if_nonfinite=True)
            optim.step()
            losses.append(loss.detach())
        schedule.step()
        if epoch%10==0 or epoch==cfg['epochs']:
            trace.append([epoch,float(torch.stack(losses).mean()),time.monotonic()-start])
            print(root.name,seed,trace[-1],flush=True)
    dest=root/f'seed-{seed}.pt'
    with dest.open('xb') as f:
        torch.save(dict(state=model.state_dict(),stats=stats,scales=(center,std,mu,sigma),seed=seed,kinds=kinds,
                        cfg=cfg,density=density,dims=dims,prior=labels.mean(0)),f)
    actual=forward(model,data,center,std,mu,sigma,density)
    saved=torch.load(dest,map_location='cuda',weights_only=True)
    copied=net(saved['dims'],saved['prior'],cfg)
    copied.load_state_dict(saved['state'])
    replay=forward(copied,data,*saved['scales'],saved['density'])
    torch.testing.assert_close(replay,actual,atol=0,rtol=0)
    return actual,dict(seed=seed,initial=init,order=idx_hash.hexdigest(),history=trace,sha256=sha(dest),
                       encoders=kinds,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())


def main():
    out,x,data,old=[Path(os.environ[k]) for k in ('OUT','X','DATA','OLD')]
    cfg=read(out/'configs/meal.json')
    args=SimpleNamespace(rgb=x/'locked-rgb',data=data,features=[x/'large'],device='cuda',encoders=['dinov2','siglip2'])
    (ids,query),blocks,hashes=inputs(args)
    assert hashes==read(old/'quant-difference/protocol.json')['features']
    rows=train_rows(args,'nutrition',ids)
    names,y=targets(rows,'cuda')
    assert len(ids)==2338 and len(query)==414 and len(names)==151
    results={k:[] for k in ['direct','density']}
    states={k:[] for k in results}
    for k in results:(out/k).mkdir()
    for kinds,pos in [(args.encoders,0),(['siglip2'],1)]:
        stats,features=normalize(blocks,kinds,'cuda')
        for seed in cfg['seeds'][pos::2]:
            for tag in results:
                torch.cuda.reset_peak_memory_stats()
                pred,meta=train(features,stats,y,len(names),cfg,seed,kinds,out/tag,tag=='density')
                results[tag].append(pred)
                states[tag].append(meta)
            for k in ('initial','order','seed'):
                assert states['direct'][-1][k]==states['density'][-1][k]
        del features,stats
        torch.cuda.empty_cache()
    for tag in results:
        numbers=torch.stack(results[tag])
        assert numbers.shape==(3,414,5) and torch.isfinite(numbers).all()
        np.save(out/tag/'pred.npy',numbers.numpy())
        write_json(out/tag/'protocol.json',dict(ids=query,features=hashes,training=states[tag],
                   config=cfg,predictions_sha=sha(out/tag/'pred.npy'),train=len(ids)))
    print('Three matched pairs, identical initialization and sampling, all six reloads exact.')


if __name__=='__main__':main()
