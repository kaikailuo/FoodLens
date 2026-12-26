"""Fixed ten-beam candidate agreement under Train-only CIDEr-D document frequencies."""
import os,math,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scripts.ensemble import indexed,sha
from scripts.night_candidates import STOP
from foodlens.caption_metrics import CiderScorer,metric_text
from foodlens.ensemble import rank_caption
from foodlens.text import tokenize
from foodlens.runtime import write_jsonl,write_json


def main():
    old,r,out,x=(Path(os.environ[k]) for k in ('L0','R','OUT','X'))
    path=r/'paired/df.json'
    assert sha(path)==json.loads((old/'paired-scst/protocol.json').read_text())['df']
    df=json.loads(path.read_text())
    assert df['split']=='train' and df['documents']==17758
    freq=defaultdict(float,{tuple(g):n for g,n in df['df']})
    ids=list(indexed(x/'locked-rgb/caption-val.jsonl'))
    assert not set(ids)&set(df['sample_ids'])
    bundle=old/'mix-new'
    protocol=json.loads((out/'candidates/protocol.json').read_text())
    paths=[bundle/f'beam-{j}.jsonl' for j in range(10)]
    visual=bundle/'rank/cosine.json'
    phrases=old/'phrases/mix-new/protocol.json'
    assert [sha(p) for p in paths]==protocol['beams']
    assert sha(visual)==protocol['visual'] and sha(phrases)==protocol['phrase']
    beams=list(map(indexed,paths))
    image=np.array(json.loads(visual.read_text())['scores'])
    agreement=np.array(json.loads(phrases.read_text())['phrase_scores'])
    output=[]
    for start in range(0,len(ids),64):
        scor=CiderScorer()
        scor.df_mode='fixed_training_cache'
        scor.ref_len=math.log(df['documents'])
        scor.document_frequency=freq
        groups=[[b[k] for b in beams] for k in ids[start:start+64]]
        for group in groups:
            texts=[metric_text(r['caption']) for r in group]
            for j,txt in enumerate(texts):
                scor+=(txt,texts[:j]+texts[j+1:])
        scores=np.array(scor.compute_cider()).reshape(-1,10)/10.
        for j,group in enumerate(groups):
            i=start+j
            words=[[v for v in tokenize(r['caption']) if len(v)>3 and v not in STOP] for r in group]
            rep=np.array([len(v)-len(set(v)) for v in words])
            trunc=np.array([v.get('truncated',False) for v in group])
            v=image[i]+.4*agreement[i]-.012*rep-.1*trunc+.02*scores[j]
            output.append(dict(id=ids[i],**rank_caption(group,v,penalty=.02)))
    write_jsonl(out/'candidates/mbr.jsonl',output)
    write_json(out/'candidates/mbr.json',dict(df=sha(path),alpha=.02,prediction=sha(out/'candidates/mbr.jsonl')))


if __name__=='__main__':main()
