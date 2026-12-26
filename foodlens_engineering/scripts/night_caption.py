"""After inference: evaluate fixed outputs, common-DF oracle, and matched continuation."""
import json,os,sys
from pathlib import Path
import numpy as np
from foodlens.caption_metrics import score_captions,metric_text
from foodlens.ensemble import repeated_trigram
from foodlens.meteor import meteor_score
from foodlens.runtime import write_json
from foodlens.text import tokenize
from scripts.ensemble import indexed,sha
from scripts.loop_decode import category_hint
from scripts.rgb_text import contains
from scripts.night_stats import save


def protocol(ref,hyp,folder):
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    from nltk.translate.meteor_score import meteor_score as nltk_score
    ptb=PTBTokenizer()
    def tok(texts):
        result=ptb.tokenize({i:[dict(caption=s)] for i,s in texts.items()})
        assert list(result)==list(texts) and all(len(v)==1 for v in result.values())
        return result
    pr,ph=tok({i:r[0] for i,r in ref.items()}),tok(hyp)
    score,each=meteor_score(pr,ph)
    other=[nltk_score([metric_text(ref[i][0]).split()],metric_text(hyp[i]).split()) for i in ref]
    write_json(folder/'protocol.json',dict(PTB_java=score,PTB_each=each,NLTK=float(np.mean(other)),NLTK_each=other))
    print('PTB-Java',score,'NLTK',np.mean(other))


def evaluate(stage):
    out,l,x,data,pack=[Path(os.environ[k]) for k in ('OUT','L0','X','DATA','PACK')]
    rows=[r for line in (data/'caption_manifest.jsonl').open() if (r:=json.loads(line))['split']=='val']
    by_id={r['id']:r for r in rows}
    rgb=indexed(x/'locked-rgb/caption-val.jsonl')
    assert len(rows)==len(by_id)==len(rgb)==1993 and by_id.keys()==rgb.keys()
    ids=list(rgb)
    images={}
    cluster=[images.setdefault(by_id[i]['sha256'],len(images)) for i in ids]
    assert len(images)==1990
    ref={i:[by_id[i]['caption']] for i in ids}
    cats=indexed(x/'cap-text/probe/categories.jsonl')
    gate=[int(category_hint(cats[i])!=category_hint(cats[i],.05)) for i in ids]
    correct=[int(cats[i]['categories'][0]==by_id[i]['category']) for i in ids]
    folder=out/'caption-scores'
    folder.mkdir(exist_ok=True)
    if stage=='C':
        targets={'first':l/'mix-new/beam-0.jsonl',**{k:out/f'candidates/{k}.jsonl' for k in ['visual','balanced','consensus']}}
    elif stage=='mbr':
        targets={'mbr':out/'candidates/mbr.jsonl'}
    elif stage=='gate':
        targets={name:out/f'phrases/gate-{margin}/balanced.jsonl' for name,margin in [('gate0','0'),('gate05','.05')]}
    elif stage=='E':
        targets={f'{s}_{m}':base/d/f'beam-0.jsonl' for s,base,p in [('320_2026',l,'decoded'),('384_2026',l,'reg-dec'),('320_2027',out,'decoded')] for m in ['ce','scst'] for d in [p+'-'+m]}
    else:
        raise ValueError(stage)
    for name,path in targets.items():
        pred=indexed(path)
        assert pred.keys()==rgb.keys()
        hyp={i:pred[i].get('caption','') for i in ids}
        dest=folder/f'{name}.json'
        if stage=='E' and '2026' in name:
            meta=json.loads((path.parent/'protocol.json').read_text())
            train=l/(('reg-' if '384' in name else '')+'paired-'+name.split('_')[-1])
            params=json.loads((train/'protocol.json').read_text())
            assert meta['checkpoint']==sha(train/'final.pt') and meta['beams']==5
            assert params['config']['seed']==2026 and params['config']['steps']==540
            result=json.loads((path.parent/'top.json').read_text())
            check=score_captions(ref,hyp,metrics=['CIDEr-D'])
            np.testing.assert_allclose(result['scores']['CIDEr-D'],check['scores']['CIDEr-D'],rtol=1e-10)
        elif name=='balanced':
            result=json.loads((out/'caption-replay.json').read_text())
        elif dest.exists():
            result=json.loads(dest.read_text())
            assert result['prediction_sha256']==sha(path)
        else:
            result=score_captions(ref,hyp)
        assert result['samples']==1993 and not result['missing'] and not result['prediction_extras']
        result['prediction_sha256']=sha(path)
        if not dest.exists():write_json(dest,result)
        print(name,result['scores'],flush=True)
        save(pack/f'derived/cap_{name}.csv',[
            dict(i=j,image=cluster[j],gate=gate[j],correct=correct[j],
                 hit=int(contains(hyp[i],by_id[i]['category'])),repeat=int(repeated_trigram(hyp[i])),
                 truncated=int(pred[i].get('truncated',False)),failed=int(pred[i].get('status')!='ok' or not hyp[i].strip()),
                 beam=pred[i].get('source_index',0),**result['per_sample'][i]) for j,i in enumerate(ids)])
    if stage=='C':
        beams=[]
        for j in range(10):
            pred=indexed(l/f'mix-new/beam-{j}.jsonl')
            assert pred.keys()==ref.keys()
            # Same 1,993 references each time. Do not concatenate beams into the DF corpus.
            scores=score_captions(ref,{i:pred[i]['caption'] for i in ids},metrics=['CIDEr-D'])
            beams.append([scores['per_sample'][i]['CIDEr-D'] for i in ids])
        vals=np.array(beams).T
        print('oracle only',vals.max(1).mean())
        np.savez_compressed(pack/'derived/beam_cider.npz',scores=vals)
        if not (folder/'protocol.json').exists():
            protocol(ref,{i:r['caption'] for i,r in indexed(targets['balanced']).items()},folder)


if __name__=='__main__':
    evaluate(sys.argv[1])
