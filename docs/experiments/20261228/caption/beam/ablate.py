"""Fixed checkpoint 2x2 test-time experiment. No training, selection or reranking."""
import hashlib,json,sys,inspect,time,subprocess
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
O=Path(__file__).resolve().parent
OLD=O.parent/'caption-test-p14-20261228-2212'
REF=OLD/'node-04'
RGB=O.parent/'formal-5f4f319-20261223/test/rgb/caption-test.jsonl'
CK=O.parent/'loop-20261223/paired-ce/final.pt'
CATS=REF/'empty-hints.jsonl'
CACHE=Path('/tmp/foodlens-test-5f4f319-20261223')
M=Path('/root/autodl-tmp/FoodLens/data/caption_manifest.jsonl')
ARMS={'A':(1,False),'B':(1,True),'C':(5,False),'D':(5,True)}
def now(): return datetime.now(timezone.utc).isoformat()
def log(*x): print(now(),*x,flush=True)
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(path.read_text())
def rows(path):
    with path.open() as f:return [json.loads(x) for x in f]
def save(path,obj):
    with path.open('x') as f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
def infer():
    import torch
    from scripts import vit_caption as vc
    from foodlens.vit_caption import beam_search
    assert not (O/'plan.json').exists()
    assert sha(OLD/'plan.json')=='987c989092ccf813d8a1df8ff4514bcb9e4dc622559bb00d7ca16ed3efe43dbf'
    old=read(OLD/'plan.json')
    for key,x in old['code'].items(): assert sha(Path(key))==x,key
    inputs=[RGB,CK,M,CACHE/'grid/dinov2-caption-test.pt',CACHE/'grid/siglip2-caption-test.pt']
    for f in inputs: assert sha(f)==old['files'][str(f)],str(f)
    assert sha(CATS)=='bbb24f5e2a59c5e4a6362eeb363a295c2921c4e6d3232f24581e16a8a49a3519'
    assert sha(REF/'prediction.jsonl')=='61b0d38f1a64ecc423af86e90f5f062a0be1e3fe0b1f57e5cf3ef0f5cde46274'
    rgb=rows(RGB)
    ids=[r['id'] for r in rgb]
    assert len(set(ids))==len(ids)==4938 and all(set(r)=={'image','id'} for r in rgb)
    assert rows(CATS)==[dict(id=k,categories=[''],confidence=[0.]) for k in ids]
    original=inspect.getsource(beam_search)
    assert original.count('        if i >= 3:')==1
    # Local variant of the archived decoder, bypassing only the repeated-trigram mask.
    variant=original.replace('        if i >= 3:','        if False:  # no trigram mask')
    with (O/'unblocked.py').open('x') as f: f.write('import torch\n'+variant)
    from unblocked import beam_search as no_block
    pro=read(REF/'protocol.json')
    assert pro['categories']==sha(CATS) and pro['checkpoint']==sha(CK)
    assert pro['features']=={p.name:sha(p) for p in inputs[3:]}
    plan=dict(time=now(),git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        cwd=str(Path.cwd()),command='bash '+str(O/'run.sh'),gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,cuda=torch.version.cuda,code=old['code'],prior_plan=sha(OLD/'plan.json'),
        files={str(p):sha(p) for p in inputs+[CATS,REF/'prediction.jsonl',O/'run.sh',O/'ablate.py',O/'unblocked.py']},
        protocol=pro,arms={k:dict(width=v[0],no_repeat_trigram=v[1]) for k,v in ARMS.items()},
        metrics=old['metrics'],split='test',n=4938,category_hint=False,length_penalty=0.85,
        scoring='first beam, no reranking; width 1 is greedy; preserve all special-token masks; same bf16, batch size 64',
        preregistered_contrasts=['B-A','D-C','C-A','D-B','D-A','D-C-B+A'])
    save(O/'plan.json',plan)
    log('LOCKED',sha(O/'plan.json'),plan['arms'])
    seals={}
    for arm in ('D','A','B','C'):
        width,block=ARMS[arm]
        d=O/arm
        d.mkdir()
        vc.beam_search=beam_search if block else no_block
        log('START',arm,width,block)
        start=time.monotonic()
        vc.predict(SimpleNamespace(rgb=RGB.parent,split='test',checkpoint=CK,features=CACHE/'features',grid=CACHE/'grid',
                                  categories=CATS,out=d,device='cuda',beams=width,also=[]))
        assert read(d/'protocol.json')==dict(pro,beams=width)
        pred=d/'beam-0.jsonl'
        assert [x['id'] for x in rows(pred)]==ids
        seal=dict(plan=sha(O/'plan.json'),time=now(),arm=arm,n=len(ids),rgb=sha(RGB),prediction=sha(pred),
                  elapsed_sec=time.monotonic()-start,protocol=sha(d/'protocol.json'),settings=plan['arms'][arm],
                  all_beams=[sha(d/f'beam-{j}.jsonl') for j in range(width)])
        if arm=='D':
            seal['matched_archive']=sha(pred)==sha(REF/'prediction.jsonl')
            log('D byte match with prior node 04:',seal['matched_archive'])
        save(d/'seal.json',seal)
        seals[arm]=sha(d/'seal.json')
        log('SEALED',arm,len(ids),'seconds',round(seal['elapsed_sec'],2))
    save(O/'sealed.json',dict(time=now(),seals=seals,plan=sha(O/'plan.json')))
def score(arm):
    from foodlens.commands import evaluate_caption
    sealed=read(O/'sealed.json')
    assert sealed['plan']==sha(O/'plan.json') and set(sealed['seals'])==set(ARMS)
    for k,x in sealed['seals'].items():
        assert sha(O/k/'seal.json')==x and sha(O/k/'beam-0.jsonl')==read(O/k/'seal.json')['prediction']
    plan=read(O/'plan.json')
    assert sha(M)==plan['files'][str(M)]
    d=O/arm
    dest=d/'test.json'
    assert not dest.exists()
    log('SCORING',arm)
    evaluate_caption(SimpleNamespace(manifest=M,predictions=d/'beam-0.jsonl',out=dest,split='test',metrics=plan['metrics']))
    r=read(dest)
    assert len(r['per_sample'])==r['samples']==4938 and not r['missing'] and not r['prediction_extras']
    assert r['protocol']==read(REF/'test.json')['protocol'] and sha(d/'beam-0.jsonl')==read(d/'seal.json')['prediction']
    save(d/'verified.json',dict(time=now(),scores=r['scores'],result=sha(dest),sealed=sha(O/'sealed.json')))
    log('VERIFIED',arm,r['scores'],r['failed'],r['truncated'])
if __name__=='__main__':
    if not __debug__: raise RuntimeError('Validation requires assertions')
    if sys.argv[1]=='infer': infer()
    elif sys.argv[1]=='score' and sys.argv[2] in ARMS: score(sys.argv[2])
    else: raise ValueError(sys.argv)
