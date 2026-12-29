"""Frozen S3 result. Run in the AutoDL foodlens_engineering tree with PYTHONPATH=.
Run freeze, predict, score separately. No training or test-set model selection.
"""
import sys,os,json,csv,hashlib,subprocess,time,platform
from datetime import datetime,timezone
from pathlib import Path
from importlib.metadata import version
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
here=Path(__file__).resolve()
out=here.parent
eng=Path.cwd()
data=eng.parent/'data'
models=eng.parents[1]/'models'
archive=eng.parents[1]/'FoodLens-boost-20261223/foodlens_engineering/artifacts'
supp=eng/'artifacts/supplement-20261228-120919'
loop=archive/'loop-20261223'
rgb=archive/'formal-5f4f319-20261223/test/rgb/nutrition-test.jsonl'
val=archive/'rgb-20261223/locked-rgb/nutrition-val.jsonl'
old=archive/'test-loop-0b9cbd9-20261223'
lock=out/'freeze.json'
seal=out/'S3.sealed.json'
pred=out/'S3.jsonl'
def clock():
    return datetime.now(timezone.utc).isoformat()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pin(p,s):
    if sha(p)!=s:raise ValueError('SHA256 mismatch '+str(p))
def load(p):
    return json.loads(p.read_text('utf8'))
def lines(p):
    return list(map(json.loads,p.read_text('utf8').splitlines()))
def put(p,obj):
    with p.open('x', encoding='utf8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')
def manifest(p,n):
    r=lines(p)
    assert len(r)==len({v['id'] for v in r})==n and all(set(v)=={'id','image'} for v in r)
    return r
def precheck():
    pin(supp/'provenance/sources.json','48bf61d52db95223884f100e4f163b28b3524de993940a7110049c4c803de1c5')
    pin(supp/'fresh_rgb/timings.json','5692ff80537acfddb98ed41e5d9ec6d3da66e62f1d06c7bfdfc6173a7cb5a61e')
    pin(supp/'inventory/images.csv','51717e2fcaf2e7454e07183d66e0ad884874547ca3f5248a9957b6ea30a97b9c')
    pin(rgb,'e30fdedf379a29e47b98f984b8e4e9d1cad33c2d22ee47c5a893fe486c94b35d')
    pin(val,'0ff20634dda9a31e20942845fa798b2e109e645bde2eee6abe0f7711221930d9')
    pin(old/'freeze.json','5c1aba1791e93463a29a02ff10491881407cecbd52f53e62f059ce4dd7136646')
    pin(old/'meal.sealed.json','544a7491ba995e317933d6f854ba73ae1adfe7cae400a3a8304a016fe8a24a03')
    ref=load(old/'meal.sealed.json')
    assert ref['manifest']==sha(rgb) and ref['freeze']==sha(old/'freeze.json')
    codes={r['file']:r['sha256'] for r in load(supp/'provenance/sources.json')}
    for f,h in codes.items():pin(eng/f,h)
    for f in ('scripts/frozen_score.py','scripts/frozen_test.py','scripts/rgb_compare.py'):
        codes[f]=sha(eng/f)
    v=load(supp/'fresh_rgb/timings.json')['systems'][0]
    assert v['system']=='S3' and v['batch']==8 and v['selection']==dict(threshold=.18,minimum=.75,shrink=.45,vote=0.,portion=0.)
    pin(supp/'fresh_rgb/S3.jsonl',v['prediction_sha256'])
    inputs={}
    for name,seeds in [('meal-extra',[42,123,777]),('quant-difference',[2026,123,777])]:
        p=loop/name/'protocol.json'
        protocol=load(p)
        assert protocol['config']['seeds']==seeds
        inputs[name]=sha(p)
        for s in seeds:
            key=f'{name}/{s}'
            pin(loop/name/f'seed-{s}.pt',v['weight_sha256'][key])
    records=manifest(rgb,506)
    rows=[r for r in csv.DictReader((supp/'inventory/images.csv').read_text('utf-8-sig').splitlines()) if r['split']=='test']
    assert [(r['id'],r['image']) for r in records]==[(r['id'],r['path']) for r in rows]
    def verify_image(r):
        p=(data/r['path']).resolve()
        assert p.is_relative_to((data/'images/test').resolve())
        pin(p,r['sha256'])
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(verify_image,rows))
    return dict(script=sha(here),source=codes,selection=v['selection'],heads=inputs,weights=v['weight_sha256'],
                val_control=v['prediction_sha256'],test_manifest=sha(rgb),images_inventory=sha(supp/'inventory/images.csv'),
                historical_seal=sha(old/'meal.sealed.json'),S0=ref['prediction'],excluded=load(old/'freeze.json')['excluded'],
                annotation='8e7f3ad1666c344b600fcd8799dc3f61a6cfb466affe9a82ea0e994b25f63b34')
def freeze():
    assert not lock.exists() and not pred.exists()
    inputs=precheck()
    assert len(set(inputs['excluded']))==12
    import torch
    from scripts import supp_rgb_bench as b
    from scripts.rgb_features import FILES
    for k,d in b.MODEL_DIRS.items():
        pin(models/d/b.SPECS[k]['file'],inputs['weights'][k])
        for f,h in FILES[k].items():pin(models/d/f,h)
    from foodlens.caption_metrics import check_metric_dependencies
    check_metric_dependencies(['BLEU-4','METEOR','ROUGE-L','CIDEr-D'])
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    put(lock,dict(time=clock(),name='S3',split='test',samples=506,inputs=inputs,git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        device=torch.cuda.get_device_name(0),cuda=torch.version.cuda,python=platform.python_version(),
        dependencies={x:version(x) for x in ('torch','torchvision','transformers','numpy','pillow','pycocoevalcap')},
        encoders={k:b.SPECS[k] for k in b.MODEL_DIRS},views=['RGB','plate','mirror crop','rotated crop'],
        portion='meal-extra V4: mean of 42,777 (DINOv2+SigLIP2) and 123 (SigLIP2), each 4 views',
        totals='quant-difference: mean of 2026,777 (DINOv2+SigLIP2) and 123 (SigLIP2), first 2 views only',
        inference='batch=8, threads=2, BF16 encoders, FP16 feature rounding, FP32 heads, no generators, no tuning, one test pass',
        scoring='FoodLens all 506 + predefined 494 sensitivity only; paired S3 minus sealed S0, block length 10, 5000 draws seed 42, 95% percentile intervals; g, kcal, squared units for MSE',
        metrics=['BLEU-4','METEOR','ROUGE-L','CIDEr-D','foodlens.metrics.evaluate_records']))
    with (out/'freeze.sha256').open('x') as f:f.write(sha(lock)+'  freeze.json\n')
    print('FROZEN',clock(),sha(lock),flush=True)
def verify():
    pin(lock,(out/'freeze.sha256').read_text().split()[0])
    inputs=load(lock)['inputs']
    pin(here,inputs['script'])
    for f,h in inputs['source'].items():pin(eng/f,h)
    return inputs
def predict():
    plan=verify()
    assert plan==precheck() and not seal.exists() and not pred.exists()
    import torch
    from scripts import supp_rgb_bench as b
    torch.set_num_threads(2)
    device=torch.device('cuda')
    assert torch.cuda.get_device_name(0)==load(lock)['device']
    rows=manifest(rgb,506)
    print('START',clock(),'RGB-only',len(rows),flush=True)
    with torch.inference_mode():
        names,groups,digests=b.load_heads(loop,False,device)
        nets={}
        assert len(names)==151 and list(map(len,groups))==[3,3]
        for k,d in b.MODEL_DIRS.items():
            folder=models/d
            cfg=load(folder/'preprocessor_config.json')
            net=b.load_encoder(k,folder,device)
            nets[k]=(net,b.SPECS[k]['nutrition'],cfg['resample'],torch.tensor(cfg['image_mean'],device=device),torch.tensor(cfg['image_std'],device=device))
            digests[k]=b.SPECS[k]['sha256']
        assert digests==plan['weights']
        def batch(records):
            images=[b.crops(b.safe_image_path(data,r['image'])) for r in records]
            blocks=b.rgb_features(nets,images,device)
            res=b.run_heads(names,groups,blocks,[r['id'] for r in records],plan['selection'])
            return ''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in res)
        sample=batch(manifest(val,414)[:8])
        assert list(map(json.loads,sample.splitlines()))==lines(supp/'fresh_rgb/S3.jsonl')[:8]
        print('Warmup on Val only. Exact match 8/8.',clock(),flush=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        parts=[]
        for i in range(0,len(rows),8):
            parts.append(batch(rows[i:i+8]))
            if i%128==120: print('Completed',i+8,flush=True)
        payload=''.join(parts)
        torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        peak=torch.cuda.max_memory_allocated()
        reserved=torch.cuda.max_memory_reserved()
        counts={k:sum(p.numel() for p in v[0].parameters()) for k,v in nets.items()}
        for group,kind in zip(groups,('V4','QuantityNet')):
            for m,s in group:counts[kind+'_'+str(s['seed'])]=sum(p.numel() for p in m.parameters())
    with pred.open('x',encoding='utf8') as f:f.write(payload)
    got=lines(pred)
    assert [r['id'] for r in got]==[r['id'] for r in rows]
    assert all(r['status']=='ok' and not b.validate_record(r['record']) for r in got)
    verify()
    put(seal,dict(time=clock(),freeze=sha(lock),n=len(got),manifest=sha(rgb),prediction=sha(pred),file=pred.name))
    put(out/'timings.json',dict(device=torch.cuda.get_device_name(),batch=8,samples=len(got),seconds=seconds,ms_per_image=seconds*1000/len(got),
        images_per_second=len(got)/seconds,peak_allocated_bytes=peak,peak_reserved_bytes=reserved,parameters=counts,total_parameters=sum(counts.values()),
        warmup='first 8 validation images. All match historical fresh RGB.',
        scope='Test file reads to in-memory JSON. Excludes model load, validation warmup, output writes, metrics. One measured pass.'))
    print('SEALED',clock(),len(got),sha(pred),seconds,'s',flush=True)
def score():
    plan=verify()
    sig=load(seal)
    assert sig['n']==506 and sig['freeze']==sha(lock) and sig['manifest']==sha(rgb)
    pin(pred,sig['prediction'])
    from scripts.frozen_score import evaluate_meal
    from scripts.ensemble import indexed
    from scripts.rgb_compare import nutrition
    label=data/'annotations/test.jsonl'
    pin(label,plan['annotation'])
    gt=lines(label)
    truth={r['dish_id']:r['target'] for r in gt}
    assert len(gt)==len(truth)==506 and all(r['split']=='test' for r in gt)
    pin(old/'meal/nutrition.jsonl',plan['S0'])
    base=indexed(old/'meal/nutrition.jsonl')
    after=indexed(pred)
    assert list(base)==list(after)==list(truth)
    print('SCORE',clock(),len(gt),flush=True)
    for n,omit,src,fp in [(506,set(),'meal-test.json','3a7d9715496013bcad30dfb0485ad56bb5644f5536657a8c072801053ad8cf52'),(494,set(plan['excluded']),'meal-494.json','7ab3a7e50c07b308c298bab2c32fe213a2dbcc3c16f415d739b57ba6bdfb7f5a')]:
        dest=out/f'S3-{n}.json'
        t={k:v for k,v in truth.items() if k not in omit}
        assert len(t)==n
        x={k:base[k] for k in t}
        y={k:after[k] for k in t}
        pin(old/src,fp)
        if not dest.exists():evaluate_meal(t,y,dest)
        if not (out/f'paired-{n}.json').exists():
            comp=nutrition(load(old/src),load(dest),t,x,y)
            put(out/f'paired-{n}.json',comp)
        print('COMPARED',clock(),n,flush=True)
    pin(pred,sig['prediction'])
    verify()
    print('DONE',clock(),flush=True)
if __name__=='__main__':
    assert __debug__ and sys.flags.optimize==0
    {'freeze':freeze,'predict':predict,'score':score}[sys.argv[1]]()
