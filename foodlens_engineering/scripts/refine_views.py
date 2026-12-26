"""Extra validation-time views only. Retain unmodified input and compare on matched weights."""
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image,ImageOps
import torch
from torch.utils.data import DataLoader
from foodlens.data import safe_image_path
from foodlens.runtime import write_json,write_jsonl
from foodlens.schema import assemble,TOTAL_FIELDS
from scripts.ensemble import indexed,sha
from scripts.loop_meal import PortionNet,predict
from scripts.loop_integrate import inputs
from scripts.loop_records import mix,output
from scripts.refine_folds import read,replay_quantity
from scripts.refine_stack import load_fold,item_features,probability
from scripts.rgb_features import Views,SPECS,FILES,load_encoder,encode
from scripts.rgb_nutrition import targets
from scripts.rgb_probe import train_rows


class Extra(Views):
    def __getitem__(self,i):
        with Image.open(safe_image_path(self.data,self.rows[i]['image'])) as im:
            rgb=im.convert('RGB')
            w,h=rgb.size
            crop=rgb.crop((round(.2*w),0,w,round(.95*h)))
            second=rgb.crop((round(.18*w),0,w,h))
            views=[ImageOps.flip(rgb),ImageOps.flip(crop),ImageOps.mirror(crop),ImageOps.mirror(second)]
            return torch.from_numpy(np.stack([np.asarray(v.resize((self.side,self.side),self.resample)) for v in views]))


@torch.inference_mode()
def extract(out,x,data,model_dir,k):
    rgb=x/'locked-rgb/nutrition-val.jsonl'
    dest=out/'extra-views'
    dest.mkdir(exist_ok=True)
    pt=dest/(k+'.pt')
    if pt.exists():raise FileExistsError(pt)
    cfg=read(model_dir/'preprocessor_config.json')
    ds=Extra(rgb,data,'nutrition',SPECS[k]['nutrition'],cfg['resample'])
    assert len(ds)==414
    model=load_encoder(k,model_dir,torch.device('cuda'))
    mean=torch.tensor(cfg['image_mean'],device='cuda')
    std=torch.tensor(cfg['image_std'],device='cuda')
    loader=DataLoader(ds,batch_size=12,num_workers=4,pin_memory=True)
    def batch(b):
        pix=b.flatten(0,1).cuda(non_blocking=True)
        pix=((pix.float()/255.-mean)/std).permute(0,3,1,2).contiguous()
        return encode(model,k,pix.to(model.dtype),True,8)
    batch(torch.stack([ds[i] for i in range(12)]))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t=time.monotonic()
    blocks={}
    for i,b in enumerate(loader):
        vals=batch(b)
        for label,z in vals.items():
            blocks.setdefault(label,[]).append(z.unflatten(0,b.shape[:2]).cpu().half())
        if i%10==0:print(k,'batches',i+1,len(loader),flush=True)
    torch.cuda.synchronize()
    dt=time.monotonic()-t
    tensors={key:torch.cat(lst) for key,lst in blocks.items()}
    assert all(torch.isfinite(v).all() and v.shape[:2]==(414,4) for v in tensors.values())
    meta=dict(kind=k,manifest=sha(rgb),spec=SPECS[k],processor=FILES[k]['preprocessor_config.json'],dtype=str(model.dtype),
              views=['vflip_full','vflip_plate','mirror_plate','mirror_wide'],grid_side=8,n=414,warmup=12,batch=12,
              seconds=dt,ms_image=dt*1000/414,peak=torch.cuda.max_memory_allocated())
    with pt.open('xb') as f:torch.save(dict(ids=[r['id'] for r in ds.rows],protocol=meta,**tensors),f)
    write_json(pt.with_suffix('.json'),dict(**meta,sha256=sha(pt)))
    print(k,dt,'seconds, 4 added views per source image',flush=True)


def weighted_median(x,w):
    if len(x)==0 or np.any(w<=0) or not np.isfinite(x).all() or not np.isfinite(w).all():
        raise ValueError('invalid weighted sample')
    idx=np.argsort(x,kind='stable')
    return x[idx[np.searchsorted(np.cumsum(w[idx]),w.sum()/2)]]


def fit_portion(out,x,data):
    params=np.load(out/'decision.npz')
    ids=list(indexed(x/'locked-rgb/nutrition-train.jsonl'))
    rows=train_rows(SimpleNamespace(rgb=x/'locked-rgb',data=data),'nutrition',ids)
    assert len(rows)==2338 and all(q['split']=='train' for q in rows)
    names,y=targets(rows,'cpu')
    y=y.numpy()
    cases=[]
    for k in range(5):
        proto,d=load_fold(out,k)
        ix=np.asarray(proto['indices'])
        cols=[names.index(n) for n in proto['names']]
        grams=y[ix][:,np.array(cols)+len(names)]
        matched=y[ix][:,cols]
        p=probability(item_features(d),params)
        s=d['prob']
        order=np.argsort(np.argsort(-s,1,kind='stable'),1,kind='stable')
        top=np.maximum(1,np.rint(.75*d['meal'][:,5:6]))
        mask=(s>=.18)|(order<top)
        raw=np.maximum(.1,d['mass']*(.55+.45*s))
        cases.append(np.stack([v[mask] for v in [p,raw,grams,matched]],1))
    arr=np.vstack(cases)
    inds=np.digitize(arr[:,0],params['bins'])
    stats=[]
    for i in range(5):
        _,est,true,match=arr[inds==i].T
        assert len(est)>20
        factor=weighted_median(true/est,est*(1+match))
        stats.append(dict(n=len(est),matched=int(match.sum()),factor=float(np.clip(factor,.65,1.2))))
    write_json(out/'cost-fit.json',dict(split='Train',n=len(rows),stats=stats,bins=params['bins'].tolist(),
                model_sha=sha(out/'decision.npz')))
    print('OOF portions',stats)


def transform(ck,cache,views,stats):
    out=[]
    for col,(mu,sd) in enumerate(stats):
        x=torch.cat([cache[k][col][:,:views] for k in ck['kinds']],-1).cuda().float()
        out.append((None,((x-mu)/sd).clamp(-8,8).half()))
    return out


@torch.inference_mode()
def infer(out,old,x,l0,r,p1,dest):
    names,ids,sources,blocks,q,_,_=inputs(x,l0,r)
    base=indexed(old/'lists/base.jsonl')
    assert ids==list(base) and sha(old/'lists/base.jsonl')==sha(l0/'recipes2/base_recall.jsonl')
    inventory=read(p1/'inputs_outputs.json')
    cache={}
    for k in ('dinov2','siglip2'):
        source=x/f'large/{k}-nutrition-val.pt'
        extra=out/f'extra-views/{k}.pt'
        assert sha(source)==inventory['X/large/'+source.name]['sha256']
        assert sha(extra)==read(extra.with_suffix('.json'))['sha256']
        a,b=[torch.load(path,weights_only=True,map_location='cpu') for path in (source,extra)]
        assert a['ids']==b['ids']==ids and b['protocol']['spec']==a['protocol']['spec']==SPECS[k]
        assert b['protocol']['manifest']==a['protocol']['manifest_sha256']==sha(x/'locked-rgb/nutrition-val.jsonl')
        assert b['protocol']['processor']==a['protocol']['processor_sha256']==FILES[k]['preprocessor_config.json']
        cache[k]=[torch.cat([torch.cat((z['global'],z['mean']),-1) for z in (a,b)],1),torch.cat((a['grid'],b['grid']),1)]
    estimates={}
    probs={}
    for n in (2,6):
        heads=[]
        for prefix in ('quant','rep','quant3'):
            folder=old/(prefix+'-difference')
            cfg=read(folder/'protocol.json')
            preds=[]
            # Preserve the original even-position then odd-position FP32 reduction order.
            seeds=cfg['config']['seeds']
            for s in [*seeds[::2],*seeds[1::2]]:
                path=folder/f'seed-{s}.pt'
                assert sha(path)==cfg['checkpoints'][path.name]==inventory['OUT/'+str(path.relative_to(old))]['sha256']
                ck=torch.load(path,map_location='cuda',weights_only=True)
                data=transform(ck,cache,n,ck['stats'])
                val,_=replay_quantity(ck,data)
                preds.append(val)
            avg=torch.stack(preds).mean(0).numpy()
            if n==2:
                original=read(folder/'quantities.json')
                assert original['ids']==ids
                np.testing.assert_array_equal(avg,np.column_stack((original['totals'],original['count'])))
                print('Two-view reference exact',prefix,avg.size,flush=True)
            heads.append(avg)
        estimates[n]=np.mean(np.stack(heads).astype(float),0)
        np.save(dest/f'heads-{n}.npy',np.stack(heads))
        ml=[]
        folder=out/'folds/5'
        cfg=read(folder/'protocol.json')
        for s in (42,777,123):
            path=folder/f'seed-{s}.pt'
            assert sha(path)==cfg['files'][path.name]
            ck=torch.load(path,map_location='cuda',weights_only=True)
            assert ck['names']==names
            model=PortionNet(*ck['dimensions'],ck['prevalence'],ck['config']).cuda()
            model.load_state_dict(ck['parameters'])
            data=transform(ck,cache,n,ck['feature_stats'])
            ml.append(predict(model,data[0][1],data[1][1],ck['target_stats'])[0])
        probs[n]=torch.stack(ml).mean(0).numpy()
    _,d=load_fold(out,5)
    np.testing.assert_allclose(probs[2],d['prob'],atol=1e-6)
    main=mix(blocks,[.15,.15,.30,.40])
    main['totals']=.35*mix(blocks,[.5,.5,0,0])['totals']+.65*q['totals']
    for n in [2,6]:
        changed=dict(main,presence=.70*main['presence']+.30*probs[n])
        pred=output(names,changed,ids,sources,dict(threshold=.18,minimum=.75,vote=.08))
        for b,a in zip(base.values(),pred,strict=True):
            assert b['id']==a['id'] and all(b['record'][f]==a['record'][f] for f in TOTAL_FIELDS)
            # Isolate selection from grams for every retained ingredient.
            retained={it['name']:it['weight_g'] for it in b['record']['items']}
            for it in a['record']['items']:
                if it['name'] in retained:it['weight_g']=retained[it['name']]
        write_jsonl(dest/f'list{n}.jsonl',pred)
    matrix=read(old/'oof/calibration.json')
    assert sha(old/'oof/calibration.json')==inventory['OUT/oof/calibration.json']['sha256']
    mult=np.array(matrix['ratios'])[np.digitize(estimates[6][:,5],matrix['thresholds'])]
    for name,t in [('nine',estimates[2][:,:5]),('views',estimates[6][:,:5]),('scaled',estimates[6][:,:5]*mult)]:
        records=[]
        for b,v in zip(base.values(),t,strict=True):
            obj=assemble(b['record']['items'],[round(v[0]),*v[1:]])
            assert obj['items']==b['record']['items']
            records.append(dict(b,record=obj))
        write_jsonl(dest/f'{name}.jsonl',records)
    cost=read(out/'cost-fit.json')
    assert cost['model_sha']==sha(out/'decision.npz')
    p=probability(item_features(d),np.load(out/'decision.npz'))
    corrected=[]
    for i,b in enumerate(base.values()):
        items=[]
        for item in b['record']['items']:
            j=names.index(item['name'])
            idx=np.digitize(p[i,j],cost['bins'])
            items.append(dict(item,weight_g=max(.1,round(item['weight_g']*cost['stats'][idx]['factor'],1))))
        corrected.append(dict(b,record=dict(b['record'],items=items)))
    write_jsonl(dest/'cost.jsonl',corrected)
    print('All nine QuantityNet and three PortionNet heads replayed with two and six views.',flush=True)


if __name__=='__main__':
    out,x,data,models,old,l0,r,p1=[Path(os.environ[k]) for k in ('OUT','X','DATA','MODELS','OLD','L0','R','P1')]
    if 'extract' in sys.argv:
        for k,path in [('dinov2','dinov2-large-47b73eef'),('siglip2','siglip2-so400m-patch14-384-e8e48729')]:
            extract(out,x,data,models/path,k)
            torch.cuda.empty_cache()
    if 'fit' in sys.argv:fit_portion(out,x,data)
    if 'infer' in sys.argv:infer(out,old,x,l0,r,p1,out/('replay' if '--replay' in sys.argv else 'lists'))
