"""Evaluation-only entry. Reuse the official Java process and exact SCORE statistics."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from queue import Queue
import os
import sys
import threading
import subprocess
import json

import numpy as np
from foodlens.caption_metrics import score_captions,score_record_texts
from foodlens.ensemble import repeated_trigram
from foodlens.runtime import write_json
from foodlens.schema import TOTAL_FIELDS
from scripts.ensemble import sha,indexed
from scripts.night_meals import collect,metrics
from scripts.night_stats import save
from scripts.refine_folds import read
from scripts.rgb_text import contains


@contextmanager
def java():
    import pycocoevalcap.meteor.meteor as impl
    cwd=Path(impl.__file__).parent
    p=subprocess.Popen(['java','-Xmx2G','-jar',str(cwd/'meteor-1.5.jar'),'-','-','-stdio','-l','en','-norm'],
        cwd=cwd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,encoding='utf-8')
    q=Queue()
    cache={}
    def reader():
        for line in p.stdout:q.put(line.strip())
        q.put(None)
    thread=threading.Thread(target=reader,daemon=True)
    thread.start()
    def receive():
        ans=q.get(timeout=420)
        if ans is None:raise RuntimeError('METEOR exited')
        return ans
    def send(s):
        p.stdin.write(s+'\n')
        p.stdin.flush()
    def score(refs,hyps):
        batch=[]
        for i,ref in refs.items():
            key='SCORE ||| '+' ||| '.join(x.replace('|||',' ').replace('\n',' ') for x in [*ref,hyps[i][0]])
            if key not in cache:
                send(key)
                cache[key]=receive()
            batch.append(cache[key])
        send('EVAL ||| '+' ||| '.join(batch))
        each=[float(receive()) for _ in batch]
        return float(receive()),each
    try:
        with patch('foodlens.meteor.meteor_score',score):yield
    finally:
        p.kill()
        p.wait()
        thread.join(timeout=3)
        p.stdin.close()
        p.stdout.close()


def check(report,truth,prior=None):
    assert not report['missing'] and not report['prediction_extras']
    assert report['samples']==len(truth) and list(report['per_sample'])==list(truth)
    assert set(report['scores'])==set(metrics)
    for k in metrics:
        each=[r[k] for r in report['per_sample'].values()]
        assert np.isfinite(each).all() and np.isfinite(report['scores'][k])
        if prior:
            np.testing.assert_allclose(prior['scores'][k],report['scores'][k],rtol=1.e-11,atol=1.e-12)
            np.testing.assert_allclose([prior['per_sample'][i][k] for i in truth],each,rtol=1.e-11,atol=1.e-12)


def meals(out,old,pack,data,folder):
    path=data/'annotations/val.jsonl'
    lock=read(Path(os.environ['L0'])/'selection.json')
    assert sha(path)==lock['data']['val']
    rows=[json.loads(l) for l in path.open()]
    truth={r['dish_id']:r['target'] for r in rows}
    assert len(rows)==len(truth)==414 and all(r['split']=='val' for r in rows)
    keys=list(truth)
    arms=['base','rawD','swap','rescue','stack','portion','residual','direct','density','blend']
    preds={}
    manifest={}
    for arm in arms:
        source=(old if arm in ['base','rawD'] else out)/f'lists/{arm}.jsonl'
        ps=preds[arm]=indexed(source)
        assert ps.keys()==truth.keys()
        manifest[arm]=sha(source)
        m,anon=collect(truth,ps)
        assert m['schema_valid_rate']==1 and m['json_valid_rate']==1
        assert not m['missing_predictions'] and not m['empty_record_rate']
        for i,k in enumerate(keys):
            base=preds['base'][k]['record']
            obj=ps[k]['record']
            if arm in ['swap','rescue','stack','portion']:
                assert all(base[f]==obj[f] for f in TOTAL_FIELDS)
            else:assert obj['items']==base['items']
            if arm=='portion':assert [t['name'] for t in base['items']]==[t['name'] for t in obj['items']]
            if arm=='swap':assert len(obj['items'])==len(base['items'])
            if arm=='rescue':assert all(t in obj['items'] for t in base['items']) and len(obj['items'])<=len(base['items'])+1
            anon[i]['changed']=int(obj!=base)
        save(pack/f'derived/meal_{arm}.csv',anon)
        write_json(folder/f'{arm}.json',m)
        print('STRUCT',arm,m['name_micro_f1'],m['fn'],m['fp'],m['weight_union']['mae'],
              m['weight_matched']['mae'],m['totals']['total_calories_kcal'],flush=True)
    write_json(out/'meal-lock.json',manifest)
    corpus={}
    with java():
        for arm in arms:
            for group,count in [(0,414),(1,78),(2,165),(5,171)]:
                sample={k:v for k,v in truth.items() if not group or
                        (1 if len(v['items'])==1 else 2 if len(v['items'])<5 else 5)==group}
                assert len(sample)==count
                key=f'{arm}-{group}'
                report=score_record_texts(sample,{k:preds[arm][k] for k in sample},metrics=metrics)
                prior=read(old/f'meal-scores/{key}.json') if arm in ('base','rawD') else None
                check(report,sample,prior)
                write_json(folder/f'{key}.json',report)
                save(pack/f'derived/text_{key}.csv',[dict(i=i,**report['per_sample'][k]) for i,k in enumerate(keys) if k in sample])
                corpus[key]=report['scores']
                print('TEXT',key,count,report['scores'],flush=True)
    write_json(pack/'derived/meal_text.json',corpus)


def captions(out,old,pack,data,folder):
    x=Path(os.environ['X'])
    path=data/'caption_manifest.jsonl'
    assert sha(path)==read(Path(os.environ['L0'])/'selection.json')['data']['caption']
    rows=[r for line in path.open() if (r:=json.loads(line))['split']=='val']
    by_id={r['id']:r for r in rows}
    ids=list(indexed(x/'locked-rgb/caption-val.jsonl'))
    assert set(ids)==by_id.keys() and len(rows)==len(ids)==1993
    groups={}
    cluster=[groups.setdefault(by_id[i]['sha256'],len(groups)) for i in ids]
    assert len(groups)==1990
    ref={i:[by_id[i]['caption']] for i in ids}
    corpus={}
    with java():
        for arm in ['balanced','mbr','ridge','ridge_mbr']:
            p=out/f'caption/{arm}.jsonl'
            pred=indexed(p)
            assert list(pred)==ids and sha(p)==read(out/'caption/protocol.json')['outputs'][arm]
            hyp={k:pred[k]['caption'] for k in ids}
            result=score_captions(ref,hyp)
            prior=read(old/f'caption-scores/{arm}.json') if arm in ['balanced','mbr'] else None
            check(result,ref,prior)
            write_json(folder/f'{arm}.json',result)
            save(pack/f'derived/cap_{arm}.csv',[dict(i=j,image=cluster[j],beam=pred[i]['source_index'],
                hit=int(contains(hyp[i],by_id[i]['category'])),repeat=int(repeated_trigram(hyp[i])),
                truncated=int(pred[i].get('truncated',False)),failed=int(not hyp[i].strip() or pred[i]['status']!='ok'),
                **result['per_sample'][i]) for j,i in enumerate(ids)])
            corpus[arm]=result['scores']
            print('CAPTION',arm,result['scores'],flush=True)
    write_json(pack/'derived/caption_text.json',corpus)


if __name__=='__main__':
    out,old,pack,data=[Path(os.environ[v]) for v in ('OUT','OLD','PACK','DATA')]
    folder=out/(sys.argv[1]+'-scores')
    folder.mkdir()
    {'meal':meals,'caption':captions}[sys.argv[1]](out,old,pack,data,folder)
