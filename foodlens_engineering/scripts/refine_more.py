"""Score follow-up contrasts on Val only. No test-stage imports."""
from pathlib import Path
import json
import os
import sys
import numpy as np
from scripts.refine_score import java,check,score_captions,score_record_texts,collect,metrics
from scripts.ensemble import sha,indexed
from scripts.night_stats import save
from scripts.refine_folds import read
from foodlens.runtime import write_json
from foodlens.schema import TOTAL_FIELDS
from foodlens.ensemble import repeated_trigram
from scripts.rgb_text import contains


def continued(out,old,data,pack):
    dest=out/'second-scores'
    dest.mkdir()
    manifest=data/'caption_manifest.jsonl'
    assert sha(manifest)==read(Path(os.environ['L0'])/'selection.json')['data']['caption']
    rows=[r for l in manifest.open() if (r:=json.loads(l))['split']=='val']
    lookup={r['id']:r for r in rows}
    ids=list(indexed(Path(os.environ['X'])/'locked-rgb/caption-val.jsonl'))
    assert len(rows)==len(lookup)==len(ids)==1993 and set(ids)==lookup.keys()
    ref={key:[lookup[key]['caption']] for key in ids}
    groups={}
    cluster=[groups.setdefault(lookup[i]['sha256'],len(groups)) for i in ids]
    assert len(groups)==1990
    paths={}
    train=[]
    for width in (320,384):
        start=None
        for tag in ('orig','ce','scst'):
            arm=f'{width}_{tag}'
            folder=out/f'single-{width}-{tag}'
            paths[arm]=folder/'beam-0.jsonl'
            info=read(folder/'protocol.json')
            assert info['beams']==5
            if tag=='orig':
                start=info['checkpoint']
                prior=read(old/'gate-0/protocol.json')
                assert start==(prior['checkpoint'] if width==320 else prior['also'][0])
                continue
            ck=out/f's2-{width}-{tag}'
            p=read(ck/'protocol.json')
            ok=read(ck/'done.json')
            assert p['checkpoint']==start and p['config']==read(out/'configs/continuation.json')
            assert ok['steps']==540 and p['mode']==tag and info['checkpoint']==sha(ck/'final.pt')
            if tag=='scst':assert p['df']==sha(Path(os.environ['R'])/'paired/df.json')
            train.append(dict(split='Train',n=17280,seed=2028,arm=arm,steps=540,seconds=ok['seconds'],
                      start_sha=start,end_sha=info['checkpoint'],status='4090D'))
    save(pack/'tables/second_training.csv',train)
    paths['samegpu']=old/'phrases/gate-0/balanced.jsonl'
    for tag in ('ce','scst'):
        paths['mixed_'+tag]=out/f'phrases/ensemble-{tag}/balanced.jsonl'
        meta=read(out/f'ensemble-{tag}/protocol.json')
        locked=read(old/'gate-0/protocol.json')
        for key in ('categories','threshold','length_penalty','beams','features'):assert meta[key]==locked[key]
        assert meta['checkpoint']==sha(out/f's2-320-{tag}/final.pt')
        assert meta['also']==[sha(out/f's2-384-{tag}/final.pt'),locked['also'][1]]
    corpus={}
    with java():
        for arm,path in paths.items():
            pred=indexed(path)
            assert list(pred)==ids
            hyp={k:pred[k]['caption'] for k in ids}
            report=score_captions(ref,hyp)
            check(report,ref,read(old/'caption-scores/gate0.json') if arm=='samegpu' else None)
            write_json(dest/f'{arm}.json',report)
            save(pack/f'derived/cap_{arm}.csv',[dict(i=j,image=cluster[j],beam=pred[i].get('source_index',0),
                 hit=int(contains(hyp[i],lookup[i]['category'])),repeat=int(repeated_trigram(hyp[i])),
                 truncated=int(pred[i].get('truncated',False)),failed=int(not hyp[i].strip() or pred[i]['status']!='ok'),
                 **report['per_sample'][i]) for j,i in enumerate(ids)])
            corpus[arm]=report['scores']
            print('SECOND',arm,report['scores'],flush=True)
    write_json(pack/'derived/second_text.json',corpus)


def views(out,old,data,pack):
    dest=out/'view-scores'
    dest.mkdir()
    manifest=data/'annotations/val.jsonl'
    assert sha(manifest)==read(Path(os.environ['L0'])/'selection.json')['data']['val']
    rows=[json.loads(l) for l in manifest.open()]
    truth={r['dish_id']:r['target'] for r in rows}
    assert len(rows)==len(truth)==414 and all(r['split']=='val' for r in rows)
    base=indexed(old/'lists/base.jsonl')
    corpus={}
    arms=['list2','list6','cost','nine','views','scaled']
    preds={}
    for arm in arms:
        pred=preds[arm]=indexed(out/f'lists/{arm}.jsonl')
        assert pred.keys()==truth.keys()
        m,anon=collect(truth,pred)
        assert m['schema_valid_rate']==1 and m['json_valid_rate']==1 and not m['empty_record_rate']
        for i,k in enumerate(truth):
            b,o=base[k]['record'],pred[k]['record']
            if arm in ['cost','list2','list6']:
                assert all(b[f]==o[f] for f in TOTAL_FIELDS)
                if arm=='cost':assert [v['name'] for v in b['items']]==[v['name'] for v in o['items']]
            else:assert b['items']==o['items']
            anon[i]['changed']=int(b!=o)
        save(pack/f'derived/meal_{arm}.csv',anon)
        write_json(dest/f'{arm}.json',m)
        print('STRUCT',arm,m['name_micro_f1'],m['fn'],m['fp'],m['weight_union']['mae'],m['weight_matched']['mae'],
              m['totals']['total_calories_kcal'],flush=True)
    with java():
        for arm in arms:
            for group,n in [(0,414),(1,78),(2,165),(5,171)]:
                subset={k:v for k,v in truth.items() if not group or (1 if len(v['items'])==1 else 2 if len(v['items'])<5 else 5)==group}
                assert len(subset)==n
                key=f'{arm}-{group}'
                report=score_record_texts(subset,{k:preds[arm][k] for k in subset},metrics=metrics)
                check(report,subset)
                write_json(dest/f'{key}.json',report)
                save(pack/f'derived/text_{key}.csv',[dict(i=i,**report['per_sample'][k]) for i,k in enumerate(truth) if k in subset])
                corpus[key]=report['scores']
                print('VIEW',key,n,report['scores'],flush=True)
    write_json(pack/'derived/views_text.json',corpus)


if __name__=='__main__':
    {'views':views,'continued':continued}[sys.argv[1]](*(Path(os.environ[k]) for k in ('OUT','OLD','DATA','PACK')))
