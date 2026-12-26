"""Replay frozen visual and phrase scores. No access to validation reference captions."""
from pathlib import Path
import os,json
import numpy as np
from scripts.ensemble import indexed, sha
from foodlens.ensemble import rank_caption
from foodlens.text import tokenize
from foodlens.runtime import write_jsonl,write_json

STOP=set("with made plate bowl white some side served sauce".split())


def jaccard(content):
    sets=list(map(set,content))
    return np.array([sum(len(a&b)/max(1,len(a|b)) for j,b in enumerate(sets) if j!=i)/(len(sets)-1)
                     for i,a in enumerate(sets)])


def main():
    x,l,out=[Path(os.environ[k]) for k in ('X','L0','OUT')]
    rgb=x/'locked-rgb/caption-val.jsonl'
    images=indexed(rgb)
    assert len(images)==1993 and all(set(r)=={'id','image'} for r in images.values())
    group=l/'mix-new'
    paths=[group/f'beam-{i}.jsonl' for i in range(10)]
    beams=list(map(indexed,paths))
    meta=json.loads((l/'phrases/mix-new/protocol.json').read_text())
    c=group/'rank/cosine.json'
    cosine=json.loads(c.read_text())
    assert all(list(d)==list(images) for d in beams) and cosine['ids']==list(images)
    assert [sha(p) for p in paths]==meta['beams'] and sha(c)==meta['visual']
    assert sha(rgb)==meta['manifest'] and sha(x/'cap-text/probe/categories.jsonl')==meta['category_source']
    assert sha(x/'locked-rgb/training/caption.jsonl')==meta['train_captions']
    assert all(sha(x/'features'/k)==v for k,v in meta['features'].items())
    outputs={'visual':[],'balanced':[],'consensus':[]}
    for i,key in enumerate(images):
        rows=[d[key] for d in beams]
        words=[[w for w in tokenize(r['caption']) if len(w)>3 and w not in STOP] for r in rows]
        rep=np.array([len(w)-len(set(w)) for w in words])
        t=np.array([bool(r.get('truncated')) for r in rows])
        img=np.asarray(cosine['scores'][i])
        s=img+.4*np.array(meta['phrase_scores'][i])-.012*rep-.1*t
        for arm,scores in [('visual',img-.05*t),('balanced',s),('consensus',s+.02*jaccard(words))]:
            outputs[arm].append(dict(id=key,**rank_caption(rows,scores,penalty=.02)))
    folder=out/'candidates'
    folder.mkdir(exist_ok=False)
    for k,v in outputs.items():
        write_jsonl(folder/f'{k}.jsonl',v)
    assert sha(folder/'visual.jsonl')==sha(group/'rank/similarity.jsonl')
    assert sha(folder/'balanced.jsonl')==sha(l/'phrases/mix-new/balanced.jsonl')
    write_json(folder/'protocol.json',dict(beams=meta['beams'],visual=meta['visual'],
               phrase=sha(l/'phrases/mix-new/protocol.json'),alpha=.02,
               outputs={p.name:sha(p) for p in folder.glob('*.jsonl')}))


if __name__=='__main__':
    main()
