"""NumPy-only, portable reanalysis of the complete second-round validation results."""
import json
from pathlib import Path
import sys
import numpy as np
if __package__:
    from .night_stats import table,meal_summary,draws,save,readcsv
else:
    from night_stats import table,meal_summary,draws,save,readcsv

TEXT=['BLEU-4','METEOR','ROUGE-L','CIDEr-D']


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def compare_meals(root):
    d=root/'derived'
    scores=read(d/'meal_text.json')
    arms=['base','rawD','swap','rescue','stack','portion','residual','direct','density','blend']
    comparisons=[(k,'base' if k!='base' else '') for k in arms]+[('residual','rawD'),('density','direct'),('blend','residual')]
    if (d/'views_text.json').exists():
        scores.update(read(d/'views_text.json'))
        extra=['list2','list6','cost','nine','views','scaled']
        arms+=extra
        comparisons+=[(k,'base') for k in extra]+[('list6','list2'),('views','nine'),('scaled','views'),('nine','rawD')]
    groups=np.array([int(r['group']) for r in readcsv(d/'meal_base.csv')])
    w=np.vstack([np.ones(414),draws(414)])
    results=[]; text=[]; checks=[]
    for arm in arms:
        records=readcsv(d/f'meal_{arm}.csv')
        assert len(records)==414 and [int(r['i']) for r in records]==list(range(414))
        assert np.array_equal([int(r['group']) for r in records],groups)
        def total(key):return sum(int(float(r[key])) for r in records)
        checks.append(dict(split='Val',n=len(records),arm=arm,changed_vs_base=total('changed'),
                           missing=total('missing_predictions'),parse=total('parse_failed'),
                           schema_failed=total('schema_failed'),truncated=total('truncation_rate'),
                           empty=total('empty_record_rate'),inference_failed=total('inference_failed')))
    for group,label,n in [(0,'all',414),(1,'1',78),(2,'2-4',165),(5,'5+',171)]:
        mask=(groups==group) if group else (groups>0)
        assert mask.sum()==n
        summary={k:meal_summary(d/f'meal_{k}.csv',mask,w) for k in arms}
        pairs={k:readcsv(d/f'text_{k}-{group}.csv') for k in arms}
        for arm,vs in comparisons:
            seed='42/123/777' if arm in ['direct','density','list2','list6'] else 'OOF-42'
            if arm in ['nine','views','scaled']:seed='nine D seeds'
            if arm=='base':seed='locked'
            if arm=='rawD':seed='2026/123/777'
            status='archive replay' if arm in ['base','rawD'] else '4090D exploratory'
            for metric,(v,unit) in summary[arm].items():
                y=summary[vs][metric][0] if vs else None
                results.append(table(n,label,seed,arm,vs,metric,unit,v[0],y[0] if vs else None,
                    v[1:]-y[1:] if vs else None,status))
            assert np.array_equal([int(r['i']) for r in pairs[arm]],np.flatnonzero(mask))
            for m in TEXT:
                val=scores[f'{arm}-{group}'][m]
                base=scores[f'{vs}-{group}'][m] if vs else None
                dist=None
                if m in ['ROUGE-L','CIDEr-D']:
                    a=np.array([float(r[m]) for r in pairs[arm]])
                    np.testing.assert_allclose(a.mean(),val,atol=1.e-9)
                    if vs:
                        b=np.array([float(r[m]) for r in pairs[vs]])
                        s=w[1:,mask]
                        dist=s@(a-b)/s.sum(1)
                text.append(table(n,label,seed,arm,vs,m,'raw',val,base,dist,status))
    save(root/'tables/meal_metrics.csv',results)
    save(root/'tables/meal_text.csv',text)
    save(root/'tables/meal_coverage.csv',checks)


def captions(root,formal=False):
    d=root/'derived'
    if formal:
        scores=read(d/'test_scores.json')
        pairs=[('historical',''),('retest','historical')]
        split='Test'; n=4938
    else:
        split='Val'; n=1993
        scores=read(d/'caption_text.json')
        pairs=[('balanced',''),('mbr','balanced'),('ridge','balanced'),('ridge_mbr','balanced'),
               ('ridge_mbr','ridge'),('ridge_mbr','mbr')]
        if (d/'second_text.json').exists():
            scores.update(read(d/'second_text.json'))
            for width in ('320','384'):
                orig,ce,scst=[width+'_'+t for t in ('orig','ce','scst')]
                pairs.extend([(orig,''),(ce,orig),(scst,orig),(scst,ce)])
            pairs.extend([('samegpu','balanced'),('mixed_ce','samegpu'),('mixed_scst','samegpu'),
                          ('mixed_scst','mixed_ce'),('mixed_scst','balanced')])
    keys=sorted({a for a,_ in pairs})
    data={k:readcsv(d/('cap_'+k+'.csv')) for k in keys}
    cluster=np.array([int(r['image']) for r in data[keys[0]]])
    assert len(set(cluster))==(scores['unique'] if formal else 1990)
    for rows in data.values():
        assert [int(r['i']) for r in rows]==list(range(n))
        assert np.array_equal([int(r['image']) for r in rows],cluster)
    w=draws(n,'image',cluster)
    w/=w.sum(1,keepdims=True)
    results=[]; records=[]
    for arm,vs in pairs:
        seed='2028' if arm in ('320_ce','320_scst','384_ce','384_scst','mixed_ce','mixed_scst') else 'fixed'
        state='sealed single retest' if formal else 'Val comparison'
        if arm in ('historical','balanced','mbr','samegpu'):state='archived predictions'
        def values(k,m):return np.array([float(r[m]) for r in data[k]])
        for m in TEXT+['failed','truncated','repeat']+([] if formal else ['hit']):
            a=values(arm,m)
            v=scores[arm][m] if m in TEXT else a.mean()
            if m not in ['BLEU-4','METEOR']:np.testing.assert_allclose(a.mean(),v,rtol=1.e-8)
            base=dist=None
            if vs:
                b=values(vs,m)
                base=scores[vs][m] if m in TEXT else b.mean()
                if m not in ['BLEU-4','METEOR']:dist=w@(a-b)
            row=table(n,'all',seed,arm,vs,m,'raw' if m in TEXT else 'rate',v,base,dist,state)
            row['split']=split
            results.append(row)
        if vs:
            delta=values(arm,'CIDEr-D')-values(vs,'CIDEr-D')
            records.append(dict(split=split,n=n,images=len(set(cluster)),arm=arm,vs=vs,
                improved=int((delta>1.e-10).sum()),worse=int((delta< -1.e-10).sum()),equal=int((abs(delta)<=1.e-10).sum()),
                failures=int(values(arm,'failed').sum()),truncated=int(values(arm,'truncated').sum()),
                changed=int(values(arm,'changed').sum()) if formal else ''))
    label='test' if formal else 'caption'
    save(root/f'tables/{label}_metrics.csv',results)
    save(root/f'tables/{label}_changes.csv',records)


def main(root):
    (root/'tables').mkdir(exist_ok=True)
    compare_meals(root)
    captions(root)
    if (root/'derived/test_scores.json').exists():captions(root,True)


if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
