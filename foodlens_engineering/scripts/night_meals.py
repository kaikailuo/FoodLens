"""Score complete saved records only. Stratification is evaluation-only."""
import json
import os
import sys
from pathlib import Path
import numpy as np
from foodlens.caption_metrics import score_record_texts
from foodlens.metrics import evaluate_records
from foodlens.schema import TOTAL_FIELDS
from scripts.ensemble import indexed,sha
from scripts.night_stats import fields,save

metrics=['BLEU-4','METEOR','ROUGE-L','CIDEr-D']


def collect(truth,pred):
    result=evaluate_records(truth,pred)
    assert not result['prediction_extras'] and not result['missing_predictions']
    rows=[]
    for i,(key,target) in enumerate(truth.items()):
        m=evaluate_records({key:target},{key:pred[key]},_include_subset=False)
        d=dict(i=i,group=1 if len(target['items'])==1 else 2 if len(target['items'])<5 else 5)
        for k in ['tp','fp','fn','name_macro_f1','json_valid_rate','schema_valid_rate',
                  'truncation_rate','empty_record_rate','parse_failed','schema_failed','inference_failed',
                  'missing_predictions','all_zero_record_rate']:
            d[k]=m[k]
        for k in ['weight_union','weight_matched']:
            q=m[k]
            d[k+'_n']=q['count']
            for what in ['mae','mse']:
                d[k+'_'+what]=(q[what] or 0.)*q['count']
        for k,f in zip(TOTAL_FIELDS,fields):
            d[f]=m['totals'][k]['mae']
        r=pred[key]
        try:
            rec=json.loads(r['raw']) if 'raw' in r else r['record']
            signed=float(rec['total_calories_kcal'])-target['total_calories_kcal']
        except (TypeError,KeyError,ValueError):
            signed=-target['total_calories_kcal']
        d['bias']=signed if np.isclose(abs(signed),d['kcal']) else -d['kcal']
        rows.append(d)
    return result,rows


def main(arms):
    out,pack,data,prior=(Path(os.environ[k]) for k in ('OUT','PACK','DATA','R'))
    rows=[json.loads(l) for l in (data/'annotations/val.jsonl').read_text().splitlines()]
    truth={r['dish_id']:r['target'] for r in rows}
    assert len(truth)==len(rows)==414 and all(r['split']=='val' for r in rows)
    sub=out/'meal-scores'
    sub.mkdir(exist_ok=True)
    for arm in arms:
        path=out/'lists'/f'{arm}.jsonl'
        if arm.startswith('h'):
            path=out/arm/'best_validation_predictions.jsonl'
        if arm=='QwenF':
            path=prior/'nutrition/F.jsonl'
        pred=indexed(path)
        m,anon=collect(truth,pred)
        save(pack/f'derived/meal_{arm}.csv',anon)
        print(arm,sha(path),m['name_micro_f1'],m['fn'],m['fp'],m['weight_union']['mae'],m['totals']['total_calories_kcal'],flush=True)
        (sub/f'{arm}.json').write_text(json.dumps(m))
    if '--fast' in sys.argv:return
    for arm in arms:
        pred_path=out/'lists'/f'{arm}.jsonl'
        if arm.startswith('h'):pred_path=out/arm/'best_validation_predictions.jsonl'
        if arm=='QwenF':pred_path=prior/'nutrition/F.jsonl'
        pred=indexed(pred_path)
        for group in ([0] if arm.startswith('h') or arm=='QwenF' else [0,1,2,5]):
            dest=sub/f'{arm}-{group}.json'
            if dest.exists():continue
            t={k:r for k,r in truth.items() if not group or (1 if len(r['items'])==1 else 2 if len(r['items'])<5 else 5)==group}
            report=score_record_texts(t,{k:pred[k] for k in t},metrics=metrics)
            print(arm,group,len(t),report['scores'],flush=True)
            dest.write_text(json.dumps(report))


if __name__=='__main__':
    main([a for a in sys.argv[1:] if a!='--fast'])
