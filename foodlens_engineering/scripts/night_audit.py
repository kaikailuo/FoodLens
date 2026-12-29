"""Construct anonymous residuals using the original order, keyed by dish ID."""
import os,json
from pathlib import Path
import numpy as np
from scripts.night_stats import paired_a,save,seeds
from foodlens.schema import TOTAL_FIELDS

def read(p):
    return json.loads(p.read_text())


def main():
    out,old,data,pack=(Path(os.environ[k]) for k in ('OUT','L0','DATA','PACK'))
    rows=[json.loads(l) for l in (data/'annotations/val.jsonl').read_text().splitlines()]
    assert len(rows)==len({r['dish_id'] for r in rows})==414
    assert all(r['split']=='val' for r in rows)
    def items(r):
        return {(x['name'],x['weight_g']) for x in r['target']['items']}
    edges=[i for i,(a,b) in enumerate(zip(rows,rows[1:])) if items(a) and items(a)<items(b)
           and a['target']['total_weight_g']<b['target']['total_weight_g']]
    assert not any({v[0] for v in items(rows[i+1])-items(rows[i])}=={'carrot'} for i in edges)
    def residual(folder):
        q=read(folder/'quantities.json')
        d=dict(zip(q['ids'],q['totals'],strict=True))
        assert len(d)==len(q['ids'])==414
        return np.array([d[r['dish_id']] for r in rows])-np.array([[r['target'][k] for k in TOTAL_FIELDS] for r in rows])
    z=dict(edges=edges,A0=residual(old/'quant-direct'))
    audit=[]
    indiv={}
    for g,seed in seeds.items():
        if not (out/f'{g}-shuffle/protocol.json').exists():continue
        for arm,m in zip('BCD',['control','shuffle','difference']):
            f=out/f'{g}-{m}'
            p=read(f/'protocol.json')
            assert p['pairs']==1159 and p['config']['seeds']==list(map(int,seed.split('/')))
            assert p['features']==read(old/'quant-control/protocol.json')['features']
            z[g+arm]=e=residual(f)
            ids=read(f/'quantities.json')['ids']
            for s in p['config']['seeds']:
                pred=f/f'pred-{s}.npy'
                if pred.exists():
                    lookup=dict(zip(ids,np.load(pred)[:,1],strict=True))
                    indiv[str(s)+arm]=np.array([lookup[r['dish_id']]-float(r['target']['total_calories_kcal'])
                                                for r in rows],dtype=float)
            if arm!='C' and g!='quant3':
                h=residual(old/f'{g}-{m}')
                print('4090D vs archive',g,arm,'MSE',np.mean(e[:,1]**2),np.mean(h[:,1]**2),'mean abs output change',abs(e-h).mean(0))
            elif arm=='C':
                for s in p['config']['seeds']:
                    stats=read(f/f'shuffle-{s}.json')
                    audit.append(dict(split='Train',n=stats['links'],seed=s,contrast='C vs D',
                                unit='links',status='4090D',rate=stats['moved']/stats['links'],**stats))
    np.savez_compressed(pack/'derived/A.npz',**z)
    if len(indiv)==27:np.savez_compressed(pack/'derived/seed_residuals.npz',**indiv)
    save(pack/'tables/A_shuffle.csv',audit)
    paired_a(pack)


if __name__=='__main__':
    main()
