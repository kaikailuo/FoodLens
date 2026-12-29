"""Post-training audits including native single-example vs batched free decoding."""
import argparse
import csv
import hashlib
import json
import statistics as s
from pathlib import Path
import torch
from foodlens.data import RGBManifestDataset, read_jsonl
from foodlens.decode import predict_hybrid
from foodlens.hybrid_b import restore_supplement, generate_batch
from foodlens.runtime import write_json, runtime
from foodlens.schema import TOTAL_FIELDS
from foodlens.training import is_better


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def table(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def verify_batch(root, data):
    runtime('cuda','bf16',True)
    torch.set_num_threads(2)
    ds=RGBManifestDataset(root/'rgb_val.jsonl',data)
    images=torch.stack([ds[i]['image'] for i in range(128)]).cuda()
    results=[]
    for p in sorted(root.glob('T*/*/best.pt')):
        m,v,ck=restore_supplement(p,'cuda')
        saved=read(p.parent/'predictions.json')
        assert all(r['id']==s['id'] for r,s in zip(ds.rows,saved,strict=True))
        primary=generate_batch(m,images,v)
        assert primary==[{k:z for k,z in r.items() if k!='id'} for r in saved[:128]]
        small=generate_batch(m,images[:8],v)
        native=predict_hybrid(m,images[:8],v)
        diffs=[]
        for a,b,c in zip(primary,small,native):
            diffs.append(dict(tokens=a['raw_token_ids']==c['raw_token_ids'],
                same_batch_equal=b['record']==c['record'],record=a['record']==c['record'],
                absolute_totals=[abs(a['record'][k]-c['record'][k]) for k in TOTAL_FIELDS],
                absolute_item_grams=[abs(i['weight_g']-j['weight_g'])
                    for i,j in zip(a['record']['items'],c['record']['items']) if i['name']==j['name']]))
        results.append(dict(arm=p.parents[1].name,seed=p.parent.name,n=8,
                     restore_exact=128,tokens_equal=sum(q['tokens'] for q in diffs),
                     same_batch_equal=sum(q['same_batch_equal'] for q in diffs),
                     record_equal=sum(q['record'] for q in diffs),
                     max_diff_by_total=[max(q['absolute_totals'][k] for q in diffs) for k in range(5)],
                     max_ingredient_diff=max([w for q in diffs for w in q['absolute_item_grams']] or [0]),
                     differences=diffs))
        print(p,results[-1]['tokens_equal'],results[-1]['same_batch_equal'],results[-1]['max_diff_by_total'],flush=True)
    write_json(root/'batch_diagnostic.json',results)


def audit(out):
    root=out/'transfer'
    rows, curves, files = [],[],[]
    checks={}
    source=read(root/'source.json')['source_tensor_hashes']
    expected={'T0':(), 'T1':(), 'T2':('encoder.','grid_projection.'), 'T3':('decoder.',),
              'T4':('grid_projection.','encoder.','decoder.'), 'T5':(), 'T6':('grid_projection.','encoder.','decoder.')}
    for p in sorted(out.rglob('*.pt')):
        if ('server-only' in p.parts):
            continue
        files.append(dict(file=str(p.resolve()),relative=p.relative_to(out).as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
    filemap={r['relative']:r['sha256'] for r in files}
    table(out/'inventory/new_weights.csv',files)
    for path in sorted(root.glob('T*/*/summary.json')):
        dest=path.parent
        arm,seed=dest.parent.name,int(dest.name)
        info=read(path)
        meta=read(dest/'run.json')
        probe=read(dest/'probe.json')
        init=read(dest/'initial.json')
        shared=read(root/f'common_{seed}.json')
        assert all(shared[k]==val for k,val in init['before'].items())
        for k,v in init['after'].items():
            should=k.startswith(('visual.features.',)+expected[arm])
            assert should == (k in init['copied'])
            if not should:
                assert v==shared[k]
            elif arm!='T5':
                assert v==source[k]
        epochs=read_jsonl(dest/'epochs.jsonl')
        assert len(epochs)==info['epoch'] and len(epochs)<=30
        assert info['step']==len(epochs)*147
        for role in ('best','last'):
            assert filemap[f'transfer/{arm}/{seed}/{role}.pt']==info[role+'_sha256']
        best=None
        bad=0
        for i,r in enumerate(epochs,1):
            assert r['epoch']==i
            assert len(read(dest/'updates'/f'{i:02}.json')['values'])==147
            key=(seed,i)
            fields=(meta['seed_state'],r['rng'],r['order_sha256'],r['flip_sha256'])
            assert checks.setdefault(key,fields)==fields
            assert is_better(r['selection'],best,'hybrid',1e-6)==r['improved']
            if r['improved']:
                best=r['selection']
                best_epoch=i
                bad=0
            else:
                bad+=1
            assert bad==r['bad_epochs'] and (bad<5 or i==len(epochs))
            ce,w,t,g=r['mean_parts_norm']
            curves.append(dict(arm=arm,seed=seed,epoch=i,step=r['step'],lr=r['lr'],
                       sequence=ce,weight=w,total=t,loss=ce+w+t,grad_norm=g,
                       f1=r['selection'][0],union=r['selection'][1],normalized=r['selection'][2],
                       kcal=r['totals']['total_calories_kcal']['mae'],best=best[0],selected=int(i==info['best_epoch'])))
        assert best_epoch==info['best_epoch'] and info['best']==best and (bad==5 or len(epochs)==30)
        rows.append(dict(arm=arm,seed=seed,best=best_epoch,epochs=len(epochs),updates=info['step'],
                    f1_1=epochs[0]['selection'][0],f1_3=epochs[2]['selection'][0],f1_5=epochs[4]['selection'][0],
                    early5=s.mean(r['selection'][0] for r in epochs[:5]),best_f1=best[0],best_union=best[1],
                    best_norm_total=best[2],train_s=info['train_s'],wall_s=info['wall_s'],params=info['params'],
                    trainable=info['trainable'],peak_mib=info['train_peak']/2**20,eval_peak_mib=info['eval_peak']/2**20,
                    rgb_s=info['best_rgb_seconds'],inference_ms_per_image=info['best_rgb_seconds']*1000/414,
                    probe_grad_diff=probe['max_grad_abs_diff'],tensors_copied=len(init['copied'])))
    arms=sorted({r['arm'] for r in rows})
    assert set(expected)-{'T6'}<=set(arms)
    assert all(sorted(r['seed'] for r in rows if r['arm']==arm)==[42,2027,3407] for arm in arms)
    table(root/'training.csv',rows)
    table(root/'curves.csv',curves)
    write_json(root/'audit.json',dict(arms=arms,runs=len(rows),epochs=len(curves),steps=sum(r['updates'] for r in rows),
        checked_seed_epochs=len(checks),max_grad_difference=max(r['probe_grad_diff'] for r in rows),
        sum_train_seconds=sum(r['train_s'] for r in rows),sum_wall_seconds=sum(r['wall_s'] for r in rows),
        max_alloc_train_mib=max(r['peak_mib'] for r in rows),max_alloc_eval_mib=max(r['eval_peak_mib'] for r in rows),
        pilot_matches=(sha(out/'pilot_eager/T0/42/predictions.json')==sha(root/'T0/42/predictions.json')
                       if (out/'pilot_eager/T0/42/predictions.json').exists() else None)))
    print(read(root/'audit.json'))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('--batch-check',action='store_true')
    ap.add_argument('--data',type=Path,default=Path('../data'))
    a=ap.parse_args()
    if a.batch_check:
        verify_batch(a.root/'transfer',a.data)
    audit(a.root)
