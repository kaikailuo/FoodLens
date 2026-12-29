"""Export anonymized analysis data and verify metrics independently of model inference."""
from pathlib import Path
import os,json,shutil
import numpy as np
from scripts.night_stats import save,readcsv,main as recompute
from scripts.ensemble import sha

def read(p):return json.loads(p.read_text())


def main():
    out,pack,data=(Path(os.environ[k]) for k in ('OUT','PACK','DATA'))
    d=pack/'derived'
    for name in ('plan','extension','transfer-initial','quantity-replay','third-replay','local-judge-replay','agreement-replay'):
        p=out/f'{name}.json'
        if p.exists():shutil.copyfile(p,pack/p.name)
    if (out/'oof/calibration.json').exists():
        shutil.copyfile(out/'oof/calibration.json',pack/'oof-calibration.json')
    cap=out/'caption-scores'
    if (cap/'protocol.json').exists():
        corpus={p.stem:read(p)['scores'] for p in sorted(cap.glob('*.json')) if p.name!='protocol.json'}
        (d/'text_corpus.json').write_text(json.dumps(corpus,indent=2))
        shutil.copyfile(cap/'protocol.json',d/'protocol.json')
    t={}
    for p in sorted((out/'meal-scores').glob('*-*.json')):
        arm,group=p.stem.split('-')
        ref=read(p)
        assert ref['missing']==0 and not ref['prediction_extras']
        t[p.stem]=ref['scores']
        if group=='0':
            if arm=='base':
                prior=read(out/'replay/base_recall.metrics.json')
                assert prior['name_micro_f1']==read(out/'meal-scores/base.json')['name_micro_f1']
            if arm.startswith('h'):
                best=read(out/arm/'best_validation.json')
                actual=read(out/f'meal-scores/{arm}.json')
                epochs=[json.loads(line) for line in (out/arm/'epochs.jsonl').open()]
                assert best['epoch']==[r['epoch'] for r in epochs if r['improved']][-1]
                for k in ['name_micro_f1','weight_union','totals','schema_valid_rate']:
                    def check_numbers(a,b):
                        if isinstance(a,dict):
                            assert a.keys()==b.keys()
                            for name in a:check_numbers(a[name],b[name])
                        else:np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12)
                    check_numbers(best['structured'][k],actual[k])
        valids=[json.loads(line)['dish_id'] for line in (data/'annotations/val.jsonl').open()]
        arr=[r for r in readcsv(d/f'meal_{arm}.csv') if group=='0' or r['group']==group]
        ids=[valids[int(r['i'])] for r in arr]
        assert set(ids)==set(ref['per_sample'])
        save(d/f'text_{p.stem}.csv',[dict(i=a['i'],**ref['per_sample'][k]) for a,k in zip(arr,ids,strict=True)])
    (d/'meal_text_corpus.json').write_text(json.dumps(t,indent=2))
    summary=[]
    for arm in ['h0','h1','h2','h0r','h1r']:
        if not (out/arm/'best_validation.json').exists():continue
        e=[json.loads(l) for l in (out/arm/'epochs.jsonl').open()]
        best=read(out/arm/'best_validation.json')
        initial=read(out/arm/'initial.json')
        summary.append(dict(split='Val',n=414,seed=2027 if arm.endswith('r') else 42,arm=arm,epochs=len(e),best=best['epoch'],
                       peak_bytes=max(r['cuda_peak_bytes'] for r in e),train_val_seconds=sum(r['seconds'] for r in e),
                       checkpoint=sha(out/arm/'best.pt'),predictions=sha(out/arm/'best_validation_predictions.jsonl'),**initial))
        save(pack/f'tables/D_{arm}_epochs.csv',[dict(epoch=r['epoch'],step=r['update'],f1=r['selection'][0],
            union_g=r['selection'][1],normalized_mae=r['selection'][2],schema=r['selection'][3],
            best=r['improved'],seconds=r['seconds']) for r in e])
    if summary:save(pack/'tables/D_training.csv',summary)
    recompute(pack)


if __name__=='__main__':main()
