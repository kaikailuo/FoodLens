"""A separate single-candidate freeze, inference, seal and scoring protocol."""
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from foodlens.ensemble import rank_caption,repeated_trigram
from foodlens.text import tokenize
from foodlens.runtime import write_jsonl
from scripts.ensemble import indexed,sha
from scripts.loop_consensus import lexical_matrix
from scripts.night_candidates import STOP
from scripts.night_stats import readcsv,save,draws
from scripts.refine_caption import ridge_weights,mbr
from scripts.refine_folds import read
from scripts.rgb_features import FILES,SPECS
from scripts.rgb_probe import train_rows

METRICS=['BLEU-4','METEOR','ROUGE-L','CIDEr-D']
BASE='aef6c1b0d1edcad27297b82c9e960e3ca880e2d3'


def require(ok,reason):
    if not ok:raise ValueError(reason)


def now():return datetime.now().astimezone().isoformat()


def once(path,obj):
    with path.open('x',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')


def validate_rows(manifest,pred,expected):
    require(len(manifest)==expected and list(manifest)==list(pred),'missing, extra or reordered prediction')
    require(all(set(v)=={'id','image'} for v in manifest.values()),'RGB-only manifest required')
    for k,v in pred.items():
        require(v.get('id')==k and v.get('status')=='ok' and isinstance(v.get('caption'),str)
                and v['caption'].strip() and v.get('source_index') in range(10),'invalid prediction')
    return len(pred)


def require_seal(folder,pred,manifest,expected):
    seal=read(folder/'sealed.json')
    require(seal['freeze']==sha(folder/'freeze.json') and seal['manifest']==sha(manifest)
            and seal['prediction']==sha(pred) and seal['n']==expected and seal['split']=='test','seal mismatch')
    validate_rows(indexed(manifest),indexed(pred),expected)
    return seal


def start_score(folder):
    require((folder/'sealed.json').is_file(),'seal before score')
    require(not (folder/'score.json').exists() and not (folder/'score-start.json').exists(),'single scoring pass only')
    once(folder/'score-start.json',dict(seal=sha(folder/'sealed.json'),time=now()))


def guarded(path,expected):
    actual=sha(path)
    require(actual==expected,'changed file '+str(path))
    return actual


def resources(split):
    out,x,l0,r,prev,root,models,eng,data=[Path(os.environ[k]) for k in
                                  ['OUT','X','L0','R','PREV','ROOT','MODELS','ENG','DATA']]
    val=split=='val'
    require(split in ('val','test'),'unknown population')
    n=1993 if val else 4938
    original=read(prev/'freeze.json')
    f=Path(original['paths']['F'])/'test'
    bank=Path(original['paths']['T'])/'features'
    rgb=x/f'locked-rgb/caption-{split}.jsonl' if val else f/'rgb/caption-test.jsonl'
    category=x/'cap-text/probe/categories.jsonl' if val else f/'categories.jsonl'
    legacy=l0 if val else prev
    bundle=legacy/('mix-new' if val else 'full')
    phrases=legacy/('phrases/mix-new' if val else 'phrases/full')
    source_features=x/'features' if val else bank
    ref=read(root/'docs/experiments/loop-test-20261223/provenance.json')
    return SimpleNamespace(**locals())


def pinned(a,with_code=True):
    files={}
    def pin(p,h=None):
        value=sha(p)
        if h is not None:require(value==h,'fingerprint mismatch '+str(p))
        files[str(p)]=value
        return value
    pin(a.prev/'provenance.json',sha(a.root/'docs/experiments/loop-test-20261223/provenance.json'))
    pin(a.prev/'freeze.json',a.ref['freeze_sha256'])
    pin(a.l0/'selection.json',a.ref['selection_sha256'])
    pin(a.root/'docs/experiments/validation-20261223/selection.json',a.ref['selection_sha256'])
    pin(a.out/'qualification.json')
    pin(a.out/'configs/variants.json')
    pin(a.out/'plan.json')
    pin(a.x/'locked-rgb/input_hashes.json')
    checks=read(a.legacy/'checksums.json')
    pin(a.legacy/'checksums.json')
    def source(p):
        return pin(p,checks[str(p.relative_to(a.legacy))])
    for p in [a.bundle/'protocol.json',a.bundle/'rank/protocol.json',a.bundle/'rank/cosine.json',
              a.phrases/'balanced.jsonl',a.phrases/'protocol.json']:source(p)
    meta=read(a.phrases/'protocol.json')
    dec=read(a.bundle/'protocol.json')
    rank=read(a.bundle/'rank/protocol.json')
    require(dec['beams']==10 and dec['length_penalty']==.85 and dec['threshold']==.3 and dec['samples']==a.n,
            'original decoder changed')
    for j,h in enumerate(meta['beams']):
        require(source(a.bundle/f'beam-{j}.jsonl')==h,'changed candidate')
    require(len(meta['beams'])==10 and meta['beams']==rank['sources'],'beam source hashes')
    pin(a.bundle/'rank/cosine.json',meta['visual'])
    require(pin(a.rgb,meta['manifest'])==rank['manifest'],'rank population')
    require(pin(a.category,meta['category_source'])==dec['categories']==rank['categories'],'category inputs')
    pin(a.x/'locked-rgb/training/caption.jsonl',meta['train_captions'])
    for split in ('train','val'):pin(a.x/f'locked-rgb/caption-{split}.jsonl')
    for kind,model in [('siglip2','siglip2-so400m-patch14-384-e8e48729'),('dinov2','dinov2-large-47b73eef')]:
        for f,h in FILES[kind].items():pin(a.models/model/f,h)
        pin(a.models/model/SPECS[kind]['file'],SPECS[kind]['sha256'])
        for split,base in [('train',a.x/'features'),(a.split,a.source_features)]:
            f=f'{kind}-caption-{split}.pt'
            pin(base/f,meta['features'][f])
    require(rank['tokenizer_sha256']==FILES['siglip2']['tokenizer.json'],'tokenizer mismatch')
    weights=[]
    for path in [a.l0/'paired-scst/final.pt',a.l0/'reg-paired-scst/final.pt',a.x/'continue-scst/final.pt']:
        weights.append(pin(path,a.ref['weights'][str(path.relative_to(a.l0.parent))]))
    require(weights==[dec['checkpoint'],*dec['also']],'decoder sequence')
    pin(a.r/'paired/df.json',read(a.l0/'paired-scst/protocol.json')['df'])
    pin(a.l0/'paired-scst/protocol.json',read(a.l0/'checksums.json')['paired-scst/protocol.json'])
    if not a.val:
        source(a.prev/'full.sealed.json')
        source(a.prev/'full-test.json') # hash bytes only; scoring data remain unopened
        original=a.ref['sealed']['full']
        require(read(a.prev/'full.sealed.json')==original and original['manifest']==sha(a.rgb)
                and original['prediction']==sha(a.phrases/'balanced.jsonl')
                and original['freeze']==a.ref['freeze_sha256'],'legacy seal')
        pin(a.data/'caption_manifest.jsonl',a.ref['data']['caption_manifest.jsonl'])
        pin(a.f/'freeze.json',a.ref['previous_freeze_sha256'])
        pin(a.f/'features.json',a.original['files'][str(a.f/'features.json')])
        for kind in ('dinov2','siglip2'):
            name=f'{kind}-caption-test.pt'
            require(sha(a.bank/name)==read(a.f/'features.json')['features/'+name],'old RGB cache')
    if with_code:
        for p in sorted([*a.eng.glob('foodlens/**/*.py'),*a.eng.glob('scripts/*.py'),
                         *a.eng.glob('configs/rgb/*.json'),a.eng/'tests/test_refine.py']):pin(p)
    return files


def read_features(a):
    manifest=indexed(a.rgb)
    train=list(indexed(a.x/'locked-rgb/caption-train.jsonl'))
    ids=list(manifest)
    require(len(ids)==a.n and len(train)==17758 and not set(ids)&set(train),'population mismatch')
    if not a.val:require(not set(ids)&set(indexed(a.x/'locked-rgb/caption-val.jsonl')),'validation overlap')
    require(all(set(v)=={'id','image'} for v in manifest.values()),'RGB fields')
    blocks=[]
    for kind in ['dinov2','siglip2']:
        pair=[]
        for split,keys,base,source in [('train',train,a.x/'features',a.x/'locked-rgb/caption-train.jsonl'),
                                   (a.split,ids,a.source_features,a.rgb)]:
            obj=torch.load(base/f'{kind}-caption-{split}.pt',map_location='cpu',weights_only=True)
            p=obj['protocol']
            require(obj['ids']==keys and p['manifest_sha256']==sha(source) and p['spec']==SPECS[kind]
                    and p['processor_sha256']==FILES[kind]['preprocessor_config.json']
                    and p['task']=='caption' and p['kind']==kind,'feature identity')
            pair.append(obj)
        for key in ['global','mean']:
            blocks.append(tuple(obj[key][:,0].cuda().float() for obj in pair))
    return train,ids,blocks


@torch.no_grad()
def rerank(a,folder):
    train,ids,blocks=read_features(a)
    rows=train_rows(SimpleNamespace(rgb=a.x/'locked-rgb'),'caption',train)
    require(all(r['split']=='train' for r in rows),'non-train label in phrase model')
    words=[tokenize(r['caption']) for r in rows]
    cfg=read(a.out/'qualification.json')['policy']
    df=read(a.r/'paired/df.json')
    require(df['split']=='train' and df['documents']==17758 and set(df['sample_ids'])==set(train),'DF population')
    paths=[a.bundle/f'beam-{j}.jsonl' for j in range(10)]
    beams=[indexed(p) for p in paths]
    require(all(list(b)==ids for b in beams),'candidate order')
    groups=[[b[i] for b in beams] for i in ids]
    tokens=[tokenize(r['caption']) for g in groups for r in g]
    weights=ridge_weights(*zip(*blocks,strict=True),cfg['alpha']).cpu().numpy()
    require(np.isfinite(weights).all() and np.max(abs(weights.sum(1)-1))<1e-4,'ridge fit')
    extra=np.zeros((a.n,10))
    for order,share in zip(cfg['n_grams'],cfg['gram_weights'],strict=True):
        bank,stats=lexical_matrix(words,order)
        hyp,_=lexical_matrix(tokens,order,stats)
        for j in range(0,a.n,32):
            stop=min(j+32,a.n)
            mat=(hyp[10*j:10*stop]@bank.T).tocoo()
            scores=np.bincount(mat.row,weights=mat.data*weights[j+mat.row//10,mat.col],minlength=10*(stop-j))
            extra[j:stop]+=share*scores.reshape(-1,10)
        print('RGB-only reranking',a.split,'n-gram order',order,flush=True)
    consensus=np.vstack(list(mbr(groups,df)))
    visual=read(a.bundle/'rank/cosine.json')
    require(visual['ids']==ids,'visual input order')
    phrase=read(a.phrases/'protocol.json')['phrase_scores']
    baseline=indexed(a.phrases/'balanced.jsonl')
    result=[]
    for j,group in enumerate(groups):
        content=[[t for t in tok if len(t)>3 and t not in STOP] for tok in tokens[10*j:10*j+10]]
        rep=np.asarray([len(z)-len(set(z)) for z in content])
        trunc=np.asarray([r.get('truncated',False) for r in group])
        score=(np.asarray(visual['scores'][j])+cfg['phrase']*np.asarray(phrase[j])
               -cfg['duplicate_word']*rep-cfg['truncated']*trunc)
        # Verify the archived rank inputs without generating alternate candidate systems.
        key=ids[j]
        original=dict(id=key,**rank_caption(group,score,penalty=cfg['repeated_trigram']))
        require(original==baseline[key],'original rank inputs no longer reproduce the sealed output')
        score+=cfg['ridge']*extra[j]
        score+=cfg['other9_cider_div10']*consensus[j]
        result.append(dict(id=key,**rank_caption(group,score,penalty=cfg['repeated_trigram'])))
    write_jsonl(folder/'candidate.jsonl',result)
    validate_rows(indexed(a.rgb),indexed(folder/'candidate.jsonl'),a.n)
    np.savez_compressed(folder/'components.npz',ridge=extra,other9=consensus)
    print('Candidate complete',len(result),sha(folder/'candidate.jsonl'),flush=True)


def review(out):
    path=out/'caption/ridge_mbr.jsonl'
    require(sha(path)==sha(out/'no-answer-val/candidate.jsonl'),'Val replay changed')
    require(read(out/'qualification.json')['candidate']=='ridge_mbr','policy')
    b,c=[read(out/f'caption-scores/{arm}.json') for arm in ['balanced','ridge_mbr']]
    deltas={k:c['scores'][k]-b['scores'][k] for k in METRICS}
    old,new=[readcsv(Path(os.environ['PACK'])/f'derived/cap_{k}.csv') for k in ['balanced','ridge_mbr']]
    require(len(old)==len(new)==1993 and all(l['image']==r['image'] for l,r in zip(old,new,strict=True)),'paired Val')
    groups=np.array([int(r['image']) for r in old])
    require(len(set(groups))==1990,'unique Val images')
    draws_w=draws(len(new),'image',groups)
    diffs=np.array([float(r['CIDEr-D'])-float(l['CIDEr-D']) for l,r in zip(old,new,strict=True)])
    ci=np.percentile(draws_w@diffs/draws_w.sum(1),[2.5,97.5])
    require(abs(diffs.mean()-deltas['CIDEr-D'])<1.e-9 and ci[0]>0 and min(deltas[k] for k in METRICS[:3])>=-.001,
            'validation gate failed')
    return dict(candidate='ridge_mbr',split='Val',n=len(old),unique=1990,delta=deltas,ci95=ci.tolist(),
                prediction=sha(path),replay=sha(out/'no-answer-val/candidate.jsonl'),preserve_nutrition=True)


def check_freeze(a,directory):
    f=directory/'freeze.json'
    guarded(f,(directory/'freeze.sha256').read_text().strip())
    cfg=read(f)
    require(cfg['policy']==read(a.out/'qualification.json') and cfg['selection']==read(directory/'selection.json'),
            'selection changed')
    require(cfg['files']==pinned(a),'inputs changed')
    for path in [a.out/'no-answer-val/replay.json',a.out/'logs/suite.log',a.out/'logs/replay-val.log',
                 a.out/'prereg.sha256',a.out/'caption-scores/ridge_mbr.json',a.out/'caption-scores/balanced.json']:
        guarded(path,cfg['validation_proof'][path.name])
    return cfg


def score(a,directory):
    from foodlens.caption_metrics import score_captions
    from scripts.refine_score import check
    prediction=directory/'candidate.jsonl'
    seal=require_seal(directory,prediction,a.rgb,a.n)
    guarded(directory/'components.npz',seal['components'])
    start_score(directory)
    # This is the only entry that reads Test references or historical scores.
    source=a.data/'caption_manifest.jsonl'
    guarded(source,seal['annotation_sha'])
    rows=[r for line in source.open() if (r:=json.loads(line))['split']=='test']
    ref={r['id']:[r['caption']] for r in rows}
    pred=indexed(prediction)
    require(len(rows)==len(ref)==a.n and ref.keys()==pred.keys(),'test population')
    old=read(a.prev/'full-test.json')
    require(len(old['per_sample'])==a.n and old['per_sample'].keys()==ref.keys(),'archived outputs')
    report=score_captions(ref,{k:v['caption'] for k,v in pred.items()})
    check(report,ref)
    once(directory/'score.json',report)
    before=indexed(a.phrases/'balanced.jsonl')
    clusters={}
    mapping=[clusters.setdefault(r['sha256'],len(clusters)) for r in rows]
    for name,record,outputs in [('historical',old,before),('retest',report,pred)]:
        save(directory/f'{name}.csv',[dict(i=j,image=mapping[j],failed=int(v.get('status')!='ok' or not v['caption'].strip()),
            truncated=int(v.get('truncated',False)),repeat=int(repeated_trigram(v['caption'])),
            changed=int(v['caption']!=before[k]['caption']),**record['per_sample'][k])
            for j,k in enumerate(ref) for v in [outputs[k]]])
    once(directory/'scores.json',dict(split='Test',n=a.n,unique=len(clusters),historical=old['scores'],retest=report['scores'],
         score_sha=sha(directory/'score.json'),seal=sha(directory/'sealed.json'),completed=now()))
    print('One pass complete',a.n,report['scores'],flush=True)


def main(mode):
    a=resources('val' if mode=='replay' else 'test')
    directory=a.out/('no-answer-val' if a.val else 'locked-caption')
    if mode=='replay':
        files=pinned(a,False)
        directory.mkdir()
        rerank(a,directory)
        require(sha(directory/'candidate.jsonl')==sha(a.out/'caption/ridge_mbr.jsonl'),'validation prediction mismatch')
        once(directory/'replay.json',dict(n=a.n,sha256=sha(directory/'candidate.jsonl'),time=now(),inputs=files))
        return
    if mode=='freeze':
        require(datetime.now().strftime('%Y-%m-%d %H:%M')<'2026-12-25 22:50','time gate')
        eligible=review(a.out)
        for key in ['unit','suite','replay-val','gpu-audit-fixed','extra-views-fixed','folds-replay',
                    'meal-replay','views-replay','second-score','views-score']:
            require((a.out/f'logs/{key}.exit').read_text().strip()=='0','missing verification '+key)
        files=pinned(a)
        for p in [a.out/'no-answer-val/replay.json',a.out/'logs/suite.log',a.out/'logs/replay-val.log',
                  a.out/'prereg.sha256',a.out/'caption-scores/ridge_mbr.json',a.out/'caption-scores/balanced.json']:
            require(p.is_file(),'missing proof')
        directory.mkdir()
        once(directory/'selection.json',eligible)
        once(directory/'freeze.json',dict(created=now(),selection=eligible,policy=read(a.out/'qualification.json'),
             files=files,metrics=METRICS,base=BASE,previous_freeze=a.ref['freeze_sha256'],n=a.n,
             validation_proof={p.name:sha(p) for p in [a.out/'no-answer-val/replay.json',a.out/'logs/suite.log',
             a.out/'logs/replay-val.log',a.out/'prereg.sha256',a.out/'caption-scores/ridge_mbr.json',a.out/'caption-scores/balanced.json']}))
        with (directory/'freeze.sha256').open('x') as f:f.write(sha(directory/'freeze.json')+'\n')
        print('FROZEN',sha(directory/'freeze.json'),len(files),now(),flush=True)
        return
    check_freeze(a,directory)
    if mode=='infer':
        once(directory/'inference-start.json',dict(time=now(),freeze=sha(directory/'freeze.json')))
        rerank(a,directory)
    elif mode=='seal':
        pred=directory/'candidate.jsonl'
        validate_rows(indexed(a.rgb),indexed(pred),a.n)
        require(read(directory/'inference-start.json')['freeze']==sha(directory/'freeze.json'),'input freeze changed')
        once(directory/'sealed.json',dict(n=a.n,split='test',manifest=sha(a.rgb),freeze=sha(directory/'freeze.json'),
             prediction=sha(pred),components=sha(directory/'components.npz'),metrics=METRICS,
             annotation_sha=a.ref['data']['caption_manifest.jsonl'],time=now()))
        print('SEALED',sha(directory/'sealed.json'),now(),flush=True)
    elif mode=='score':score(a,directory)
    else:raise ValueError('unknown stage')


if __name__=='__main__':main(sys.argv[1])
