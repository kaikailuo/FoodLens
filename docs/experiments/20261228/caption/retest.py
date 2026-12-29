"""Supplement the 2026-12-23 frozen test with the six pre-selected P14 stages. No tuning."""
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone
import hashlib, json, os, sys, subprocess, time, shutil

O=Path(__file__).resolve().parent
A=O.parent
N=A/'test-loop-0b9cbd9-20261223'
L=A/'loop-20261223'
F=A/'formal-5f4f319-20261223/test'
T=Path('/tmp/foodlens-test-5f4f319-20261223')
R=Path('/root/autodl-tmp/FoodLens-sync-20261222/foodlens_engineering/artifacts/all-4090-20261223-1233/visual/b')
DATA=Path('/root/autodl-tmp/FoodLens/data')
M=DATA/'caption_manifest.jsonl'
RGB=F/'rgb/caption-test.jsonl'
CATS=F/'categories.jsonl'
CK={3:R/'best.pt',4:L/'paired-ce/final.pt',5:L/'paired-ce/final.pt',6:L/'paired-scst/final.pt'}
VAL={4:'without-hint-ce',5:'decoded-ce',6:'decoded-scst',7:'mix-new',8:'mix-new'}
CACHE={7:N/'full/beam-0.jsonl',8:N/'full/rank/similarity.jsonl'}
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(p): return json.loads(p.read_text())
def rows(p):
    with p.open() as f: return [json.loads(x) for x in f]
def save(p,x):
    with p.open('x') as f: json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def now(): return datetime.now(timezone.utc).isoformat()
def log(*args): print(now(),*args,flush=True)
def out(i): return O/f'node-{i:02d}'
def verify():
    assert sha(N/'freeze.json')==(N/'freeze.sha256').read_text().strip().split()[0]
    old=read(N/'freeze.json')
    files=[M,RGB,CATS,T/'grid/dinov2-caption-test.pt',T/'grid/siglip2-caption-test.pt']
    for p in files: assert sha(p)==old['files'][str(p)],str(p)
    rgb=rows(RGB)
    assert len(rgb)==len({r['id'] for r in rgb})==4938 and all(set(x)=={'id','image'} for x in rgb)
    assert set(x['id'] for x in rgb)==set(x['id'] for x in rows(CATS))
    v=read(R/'best_validation.json')
    assert v['epoch']==26 and round(v['text']['scores']['CIDEr-D'],5)==0.41823
    assert read(R/'run.json')['input_hashes']['manifest']==sha(M)
    files += [R/'best_validation.json',R/'run.json',N/'freeze.json',Path(__file__),*CK.values(),*CACHE.values()]
    stages={3:dict(validation=v['text']['scores'],epoch=26,decoder='greedy',checkpoint=str(CK[3]))}
    for i,tag in VAL.items():
        prot=L/tag/'protocol.json'
        val=L/tag/('rank.json' if i==8 else 'top.json')
        info=read(prot)
        assert info['samples']==1993
        assert round(read(val)['scores']['CIDEr-D'],5)==[.87121,.96045,1.03843,1.04850,1.05939][i-4]
        if i<=6:
            assert info['checkpoint']==sha(CK[i]) and info['beams']==5 and not info['also'] and info['threshold']==.30
        else:
            curr=read(N/'full/protocol.json')
            for k in ['beams','checkpoint','also','length_penalty','threshold']: assert info[k]==curr[k]
            assert curr['samples']==4938 and curr['categories']==sha(CATS)
        stages[i]=dict(validation=read(val)['scores'],source=str(val),validation_protocol=info,
                       checkpoint=str(CK[i]) if i<=6 else None,cached_prediction=str(CACHE[i]) if i>=7 else None)
        files += [prot,val]
    rank=read(N/'full/rank/protocol.json')
    assert rank['samples']==4938 and rank['manifest']==sha(RGB) and rank['categories']==sha(CATS)
    beams=[N/f'full/beam-{i}.jsonl' for i in range(10)]
    assert rank['sources']==list(map(sha,beams))
    captions=[{q['id']:q['caption'] for q in rows(p)} for p in beams]
    assert all(x['caption']==captions[x['source_index']][x['id']] for x in rows(CACHE[8]))
    files += [*beams,N/'full/protocol.json',N/'full/rank/protocol.json']
    code=['foodlens/'+s+'.py' for s in ('data','training','runtime','decode','caption_metrics','commands','vit_caption','models')]+['scripts/vit_caption.py','scripts/rgb_text.py']
    save(O/'plan.json',dict(time=now(),split='test',count=4938,metrics=old['configuration']['metrics'],nodes=stages,
        git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),cwd=str(Path.cwd()),command='bash '+str(O/'run.sh'),
        code={k:sha(Path(k)) for k in code},files={str(p):sha(p) for p in files}))
    log('CHECKED inputs, validation settings and all ten beams')
def seal(i,p):
    from foodlens.runtime import write_jsonl
    d=out(i)
    target=d/'prediction.jsonl'
    if p!=target: shutil.copyfile(p,target)
    data=rows(target)
    assert len(data)==4938 and [r['id'] for r in data]==[r['id'] for r in rows(RGB)]
    save(d/'sealed.json',dict(time=now(),n=len(data),plan=sha(O/'plan.json'),prediction=sha(target),source=str(p),rgb=sha(RGB)))
    log('SEALED',i,len(data),sha(target))
def vit(i):
    from scripts.vit_caption import predict
    from foodlens.runtime import write_jsonl
    d=out(i)
    d.mkdir()
    cat=CATS
    if i==4:
        cat=d/'empty-hints.jsonl'
        write_jsonl(cat,(dict(id=x['id'],categories=[''],confidence=[0.]) for x in rows(RGB)))
    predict(SimpleNamespace(rgb=F/'rgb',split='test',checkpoint=CK[i],features=T/'features',grid=T/'grid',
        categories=cat,out=d,device='cuda',beams=5,also=[]))
    prot=read(d/'protocol.json')
    assert prot['checkpoint']==sha(CK[i]) and prot['samples']==4938 and prot['threshold']==.30 and prot['beams']==5
    seal(i,d/'beam-0.jsonl')
def base():
    import torch
    from foodlens.training import restore_model,caption_prediction
    from foodlens.data import RGBManifestDataset
    from foodlens.decode import predict_caption
    from foodlens.runtime import runtime,write_jsonl
    d=out(3)
    d.mkdir()
    device,_=runtime('cuda')
    model,vocab,ck=restore_model(CK[3],device)
    meta=ck['metadata']
    run=read(R/'run.json')
    gen=meta['caption_generation'].copy()
    assert meta['model_family']=='B' and gen==run['caption_generation'] and gen.pop('strategy')=='greedy'
    assert meta['train_config']['category_loss_weight']==.2 and meta['train_config']['unfreeze_layer4_epoch']==1
    epoch=ck.get('epoch',ck.get('completed_epochs'))
    log('B checkpoint epoch',epoch,'keys',list(ck))
    if epoch is not None: assert epoch==26
    bs=run['train_config']['batch_size']
    ds=RGBManifestDataset(RGB,DATA)
    pred=[]
    for j,b in enumerate(torch.utils.data.DataLoader(ds,batch_size=bs,num_workers=4,shuffle=False)):
        seq=predict_caption(model,b['image'].to(device),**gen)
        pred.extend(dict(id=k,**caption_prediction(t,vocab)) for k,t in zip(b['id'],seq.tolist(),strict=True))
        if j%50==0: log('B predicted',len(pred))
    write_jsonl(d/'prediction.jsonl',pred)
    save(d/'protocol.json',dict(epoch=epoch,checkpoint=sha(CK[3]),generation=meta['caption_generation'],batch=bs,samples=len(pred)))
    seal(3,d/'prediction.jsonl')
def score(i):
    from foodlens.commands import evaluate_caption
    d=out(i)
    pred=d/'prediction.jsonl'
    sealdata=read(d/'sealed.json')
    plan=read(O/'plan.json')
    assert sha(pred)==sealdata['prediction'] and sha(O/'plan.json')==sealdata['plan'] and sha(M)==plan['files'][str(M)]
    dest=d/'test.json'
    assert not dest.exists()
    evaluate_caption(SimpleNamespace(manifest=M,predictions=pred,out=dest,split='test',metrics=plan['metrics']))
    r=read(dest)
    assert r['samples']==len(r['per_sample'])==4938 and r['protocol']==read(N/'full-test.json')['protocol']
    assert not r['missing'] and not r['prediction_extras'] and sha(pred)==sealdata['prediction']
    save(d/'verified.json',dict(time=now(),test=sha(dest),seal=sha(d/'sealed.json'),scores=r['scores']))
    log('VERIFIED',i,r['scores'])
if __name__=='__main__':
    assert __debug__
    stage=sys.argv[1]
    if stage=='verify': verify()
    elif stage=='infer':
        for arg in sys.argv[2:]:
            i=int(arg)
            log('START',i)
            if i==3: base()
            elif i<=6: vit(i)
            else:
                out(i).mkdir()
                seal(i,CACHE[i])
    elif stage=='score': score(int(sys.argv[2]))
