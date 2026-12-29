"""Estimate which phrases are likely from RGB using only a Train-centered ridge map."""
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import math
import os
import sys
import numpy as np
import torch
from torch.nn import functional as F
from foodlens.caption_metrics import metric_text,CiderScorer
from foodlens.ensemble import rank_caption
from foodlens.runtime import write_json,write_jsonl
from foodlens.text import tokenize
from scripts.ensemble import indexed,sha
from scripts.loop_consensus import lexical_matrix,read
from scripts.night_candidates import STOP
from scripts.rgb_probe import train_rows,load_rgb


def ridge_weights(train,query,alpha):
    if alpha<=0 or len(train)!=len(query) or not train:
        raise ValueError('require pairs of features and positive regularization')
    blocks=[]
    for x,z in zip(train,query,strict=True):
        mu=x.mean(0)
        blocks.append((F.normalize(x-mu),F.normalize(z-mu)))
    a,b=[torch.cat(v,1)/math.sqrt(len(blocks)) for v in zip(*blocks,strict=True)]
    # Equivalent to fitting all sparse text outputs jointly, including their intercept.
    gram=a.T@a
    gram.diagonal().add_(alpha)
    w=torch.cholesky_solve(b.T,torch.linalg.cholesky(gram)).T@a.T
    return w+(1-w.sum(1,keepdim=True))/len(a)


def mbr(groups,df):
    freq=defaultdict(float,{tuple(g):n for g,n in df['df']})
    for start in range(0,len(groups),64):
        scorer=CiderScorer()
        scorer.df_mode='fixed_training_cache'
        scorer.ref_len=math.log(df['documents'])
        scorer.document_frequency=freq
        for group in groups[start:start+64]:
            texts=[metric_text(r['caption']) for r in group]
            for j,txt in enumerate(texts):scorer+=(txt,texts[:j]+texts[j+1:])
        yield np.asarray(scorer.compute_cider()).reshape(-1,10)/10.


@torch.no_grad()
def main():
    out,x,l,r,old=(Path(os.environ[k]) for k in ('OUT','X','L0','R','OLD'))
    cfg=read(out/'configs/variants.json')['caption']
    dest=out/('caption-replay' if '--replay' in sys.argv else 'caption')
    dest.mkdir()
    args=SimpleNamespace(features=x/'features',rgb=x/'locked-rgb',encoders=['dinov2','siglip2'],device='cuda')
    train,query,features,hashes=load_rgb(args,'caption')
    assert len(train)==17758 and len(query)==1993
    labels=train_rows(args,'caption',train)
    assert all(row['split']=='train' for row in labels)
    texts=[tokenize(row['caption']) for row in labels]
    group=l/'mix-new'
    files=[group/f'beam-{j}.jsonl' for j in range(10)]
    beams=[indexed(path) for path in files]
    meta=read(l/'phrases/mix-new/protocol.json')
    orig=read(old/'candidates/protocol.json')
    assert hashes==meta['features'] and sha(args.rgb/'training/caption.jsonl')==meta['train_captions']
    assert orig['phrase']==sha(l/'phrases/mix-new/protocol.json')
    assert [sha(path) for path in files]==meta['beams']==orig['beams'] and all(list(beam)==query for beam in beams)
    assert sha(group/'rank/cosine.json')==meta['visual'] and sha(args.rgb/'caption-val.jsonl')==meta['manifest']
    visual=read(group/'rank/cosine.json')
    assert visual['ids']==query
    df_path=r/'paired/df.json'
    assert sha(df_path)==read(l/'paired-scst/protocol.json')['df']
    df=read(df_path)
    assert set(df['sample_ids'])==set(train) and df['split']=='train' and df['documents']==17758
    arrays=[features[k,f] for k in args.encoders for f in ['global','mean']]
    xs,zs=[list(x[:,0].float() for x in v) for v in zip(*arrays,strict=True)]
    w=ridge_weights(xs,zs,cfg['alpha']).cpu().numpy()
    assert np.max(abs(w.sum(1)-1))<1e-4 and np.isfinite(w).all()
    print('Train-only ridge coefficients',w.shape,'peak',torch.cuda.max_memory_allocated(),flush=True)
    groups=[[beam[i] for beam in beams] for i in query]
    words=[tokenize(row['caption']) for g in groups for row in g]
    agreement=np.zeros((len(query),10))
    for n in (1,2,3,4):
        bank,stats=lexical_matrix(texts,n)
        cand,_=lexical_matrix(words,n,stats)
        for start in range(0,len(query),32):
            stop=min(start+32,len(query))
            sim=(cand[10*start:10*stop]@bank.T).tocoo()
            pairs=sim.row//10
            scores=np.bincount(sim.row,weights=sim.data*w[start+pairs,sim.col],minlength=10*(stop-start))
            agreement[start:stop]+=.25*scores.reshape(-1,10)
        print('n-gram order',n,'vocabulary',bank.shape[1],flush=True)
    peers=np.vstack(list(mbr(groups,df)))
    total={k:[] for k in ('balanced','mbr','ridge','ridge_mbr')}
    for i,group in enumerate(groups):
        tokens=[[t for t in tokenize(row['caption']) if len(t)>3 and t not in STOP] for row in group]
        rep=np.array([len(z)-len(set(z)) for z in tokens])
        trunc=np.array([r.get('truncated',False) for r in group])
        orig_score=np.array(visual['scores'][i])+.4*np.asarray(meta['phrase_scores'][i])-.012*rep-.1*trunc
        for name in total:
            z=orig_score.copy()
            if 'ridge' in name:z+=cfg['weight']*agreement[i]
            if 'mbr' in name:z+=cfg['mbr_weight']*peers[i]
            total[name].append(dict(id=query[i],**rank_caption(group,z,penalty=.02)))
    for name,v in total.items():
        write_jsonl(dest/f'{name}.jsonl',v)
        if name in ['balanced','mbr']:assert sha(dest/f'{name}.jsonl')==sha(old/f'candidates/{name}.jsonl')
        print(name,'changed',sum(a['caption']!=b['caption'] for a,b in zip(v,total['balanced'],strict=True)))
    np.savez_compressed(dest/'scores.npz',visual=np.array(visual['scores']),phrase=meta['phrase_scores'],ridge=agreement,peer=peers)
    write_json(dest/'protocol.json',dict(train=len(train),n=len(query),features=hashes,config=cfg,df=sha(df_path),
                train_captions=meta['train_captions'],beams=meta['beams'],visual=meta['visual'],phrase=orig['phrase'],
                outputs={k:sha(dest/f'{k}.jsonl') for k in total},peak=torch.cuda.max_memory_allocated()))


if __name__=='__main__':main()
