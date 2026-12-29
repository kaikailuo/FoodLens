"""Portable NumPy-only reconstruction of paired tables from anonymous sufficient statistics."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

fields = ['weight','kcal','protein','fat','carbohydrate']
units = ['g','kcal','g','g','g']
seeds = {'quant':'2026/123/777','rep':'19/2027/87','quant3':'314/159/265'}
schema = 'split n group seed arm vs metric unit value baseline delta lo95 hi95 status'.split()


def save(path,rows,header=None):
    rows=list(rows)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=header or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def table(n,group,seed,arm,vs,metric,unit,value,baseline=None,reps=None,status='4090D'):
    ci=['',''] if reps is None else np.percentile(reps,[2.5,97.5])
    return dict(zip(schema,['Val',n,group,seed,arm,vs,metric,unit,value,
                '' if baseline is None else baseline,'' if baseline is None else value-baseline,*ci,status],strict=True))


def draws(n,kind='block',clusters=None):
    rng=np.random.default_rng(42)
    if kind=='block':
        ix=(rng.integers(0,n,size=(5000,(n+9)//10,1))+np.arange(10))%n
        ix=ix.reshape(5000,-1)[:,:n]
    else:
        k=max(clusters)+1
        ix=rng.integers(0,k,size=(5000,k))
        n=k
    w=np.zeros((5000,n))
    np.add.at(w,(np.arange(5000)[:,None],ix),1)
    return w if kind=='block' else w[:,clusters]


def paired_a(root):
    z=np.load(root/'derived/A.npz')
    ix=z['edges']
    chains=np.cumsum(np.r_[True,np.diff(ix)!=1])-1
    assert (len(ix),len(set(ix)|set(ix+1)),max(chains)+1)==(239,352,113)
    for level,w in [('single',draws(414)),('increments',draws(239,'chain',chains))]:
        rows=[]
        w/=w.sum(1)[:,None]
        for g,seed in seeds.items():
            if g+'D' not in z: continue
            for a,b in [('B',''),('C','B'),('D','B'),('D','C')]+([('A0','')] if g=='quant' else []):
                def err(arm):
                    r=z[arm if arm=='A0' else g+arm]
                    assert r.shape==(414,5) and np.isfinite(r).all()
                    return r if level=='single' else r[ix+1]-r[ix]
                for m in (['MAE','MSE'] if level=='single' else ['MAE']):
                    def values(x): return abs(err(x)) if m=='MAE' else err(x)**2
                    v=values(a)
                    ref=values(b) if b else None
                    reps=w@(v-ref) if b else None
                    for j,(f,u) in enumerate(zip(fields,units)):
                        rows.append(table(len(v),g,seed,a,b,f+'_'+m,u+('²' if m=='MSE' else ''),
                          v[:,j].mean(),ref[:,j].mean() if b else None,reps[:,j] if b else None,
                          'archived 4090' if a=='A0' else '4090D'))
        save(root/f'tables/A_{level}.csv',rows)
        for r in rows:
            if r['arm']=='D' and r['metric'].startswith('kcal'):
                print(level,r['group'],r['vs'],r['metric'],*[round(float(r[k]),3) for k in ('value','delta','lo95','hi95')])


def readcsv(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def meal_summary(path,mask,w):
    q=np.genfromtxt(path,delimiter=',',names=True,encoding='utf-8-sig')
    assert len(q)==414 and np.array_equal(q['i'],np.arange(414))
    q=q[mask]
    w=w[:,mask]
    n=w.sum(1)
    def total(x):return w@x
    def avg(x):return total(x)/n
    def divide(num,den):
        return np.divide(num,den,out=np.zeros_like(num),where=den!=0)
    res={}
    for k in ('tp','fp','fn','missing_predictions','parse_failed','schema_failed','inference_failed'):
        res[k]=(total(q[k]),'count')
    tp,fp,fn=[res[k][0] for k in ('tp','fp','fn')]
    res['micro_F1']=(divide(2*tp,2*tp+fp+fn),'ratio')
    res['precision']=(divide(tp,tp+fp),'ratio')
    res['recall']=(divide(tp,tp+fn),'ratio')
    for k in ('name_macro_f1','json_valid_rate','schema_valid_rate','truncation_rate','empty_record_rate','all_zero_record_rate'):
        res[k]=(avg(q[k]),'ratio')
    for k in ['weight_union','weight_matched']:
        cnt=total(q[k+'_n'])
        res[k+'_n']=(cnt,'items')
        for m in ['mae','mse']:
            res[k+'_'+m]=(divide(total(q[k+'_'+m]),cnt),'g' if m=='mae' else 'g²')
    for k,u in zip(fields,units):
        res[k+'_MAE']=(avg(q[k]),u)
        res[k+'_MSE']=(avg(q[k]**2),u+'²')
    res['bias']=(avg(q['bias']),'kcal')
    # Interpolate exactly as np.percentile on the expanded bootstrap sample.
    order=np.argsort(q['kcal'])
    cw=w[:,order].cumsum(1)
    for p in [50,90]:
        pos=(n-1)*p/100
        lo=(cw<=np.floor(pos)[:,None]).sum(1)
        hi=(cw<=np.ceil(pos)[:,None]).sum(1)
        v=q['kcal'][order]
        res[f'kcal_P{p}']=(v[lo]+(v[hi]-v[lo])*(pos-np.floor(pos)),'kcal')
    return res


def meals(root):
    d=root/'derived'
    weights=np.vstack([np.ones(414),draws(414)])
    groups=np.genfromtxt(d/'meal_base.csv',names=True,delimiter=',',encoding='utf-8-sig')['group']
    for label,arms in [('B',['base','threshold','minimum','original','paired']),
                       ('D',['h0','h1','h2','QwenF','h0r','h1r']),('B_weight',['plain','weighted']),('B_support',['base','supported']),
                       ('B_calibration',['rawD','calibrated'])]:
        if not (d/f'meal_{arms[0]}.csv').exists() or not (d/f'meal_{arms[1]}.csv').exists():continue
        result=[]
        for g,n in [(0,414),(1,78),(2,165),(5,171)]:
            if g and label=='D':continue
            mask=groups==g if g else groups>0
            assert mask.sum()==n
            models={}
            for arm in arms:
                path=d/f'meal_{arm}.csv'
                if not path.exists():continue
                vs='' if arm==arms[0] else ('h1' if arm=='h2' else arms[0])
                if arm=='h0r':vs=''
                if arm=='h1r':vs='h0r'
                seed='42' if label=='D' else ('42/123/777' if label=='B_weight' else 'archive')
                status='archive replay' if label=='B' or arm=='QwenF' else '4090D'
                if arm in ('h0r','h1r'):seed='2027'
                if arm=='QwenF': seed='archive'
                if label=='B_calibration':seed='2026/123/777'
                if label=='B_support':status='post hoc replay'
                values=models[arm]=meal_summary(path,mask,weights)
                for k,(v,unit) in values.items():
                    b=models[vs][k][0] if vs else None
                    result.append(table(n,{0:'all',1:'1',2:'2-4',5:'5+'}[g],seed,arm,vs,k,unit,v[0],
                              b[0] if vs else None,v[1:]-b[1:] if vs else None,status))
        save(root/f'tables/{label}_metrics.csv',result)


def caption_tables(root):
    d=root/'derived'
    scores=json.loads((d/'text_corpus.json').read_text())
    def get(name):
        data=readcsv(d/f'cap_{name}.csv')
        assert len(data)==1993
        return {k:np.array([float(r[k]) for r in data]) for k in data[0]}
    txt=['BLEU-4','METEOR','ROUGE-L','CIDEr-D']
    if 'balanced' not in scores:return
    base=get('balanced')
    weights=draws(1993,'image',base['image'].astype(int))
    assert len(np.unique(base['image']))==1990
    known={}
    def details(name,ref,stage):
        data=known[name]=get(name)
        seed=name.split('_')[1] if stage=='E' else 'fixed'
        status='archive' if stage=='E' and seed=='2026' else ('4090D' if stage=='E' or name.startswith('gate') else 'cache replay')
        ctrl=known[ref] if ref else None
        assert np.array_equal(data['image'],base['image'])
        def rows():
            for k in txt+['hit','repeat','truncated','failed']:
                value=scores[name][k] if k in txt else data[k].mean()
                comp=(scores[ref][k] if k in txt else ctrl[k].mean()) if ref else None
                dist=None
                if k in ('CIDEr-D','ROUGE-L','hit','repeat','truncated','failed'):
                    assert np.isclose(value,data[k].mean())
                    if ref:dist=(weights@(data[k]-ctrl[k]))/weights.sum(1)
                yield table(1993,'all',seed,name,ref,k,'raw' if k in txt else 'rate',value,comp,dist,status)
            if ctrl is not None:
                for split in ['gate','correct']:
                    for level in (0,1):
                        idx=data[split]==level
                        if not idx.any():continue
                        w=weights[:,idx]
                        w=w[w.sum(1)>0]
                        delta=data['CIDEr-D'][idx]-ctrl['CIDEr-D'][idx]
                        yield table(int(idx.sum()),split+'='+str(level),seed,name,ref,'CIDEr-D','raw',
                                    data['CIDEr-D'][idx].mean(),ctrl['CIDEr-D'][idx].mean(),w@delta/w.sum(1),status)
        return list(rows())
    c=[]
    for n,b in [('first',''),('visual','first'),('balanced','visual'),('consensus','balanced'),('mbr','balanced'),
                ('gate0','balanced'),('gate05','gate0')]:
        if n in scores:c+=details(n,b,'C')
    z=np.load(d/'beam_cider.npz')['scores']
    assert z.shape==(1993,10)
    for n in ('first','balanced','visual','consensus'):
        np.testing.assert_allclose(z[np.arange(1993),known[n]['beam'].astype(int)],known[n]['CIDEr-D'],rtol=1e-9,atol=1e-10)
    best=z.max(1)
    c.append(table(1993,'all','fixed','oracle','balanced','CIDEr-D','raw',best.mean(),base['CIDEr-D'].mean(),
                   weights@(best-base['CIDEr-D'])/weights.sum(1),'post hoc only, not deployable'))
    save(root/'tables/C_candidates.csv',c)
    e=[]
    for tag in ['320_2026','384_2026','320_2027']:
        if tag+'_scst' in scores:
            e+=details(tag+'_ce','','E')
            e+=details(tag+'_scst',tag+'_ce','E')
    if e:save(root/'tables/E_scst.csv',e)
    diag=json.loads((d/'protocol.json').read_text())
    save(root/'tables/C_protocol.csv',[
        table(1993,'all','fixed',name,'','METEOR','raw',v,status=status)
        for name,v,status in [('word_v1 + Java',scores['balanced']['METEOR'],'primary corpus'),
        ('PTB + Java',diag['PTB_java'],'diagnostic corpus'),('word_v1 + NLTK',np.mean(diag['NLTK_each']),'diagnostic mean')]])


def spearman(a,b):
    def rank(x):
        # Twice the midrank, with ties. Rows are independent bootstrap replicates.
        return ((x[:,:,None]>x[:,None,:]).sum(2)*2+(x[:,:,None]==x[:,None,:]).sum(2)).astype(float)
    u,v=rank(a),rank(b)
    u-=u.mean(1,keepdims=True)
    v-=v.mean(1,keepdims=True)
    denom=np.sqrt((u*u).sum(1)*(v*v).sum(1))
    return np.divide((u*v).sum(1),denom,out=np.full(len(u),np.nan),where=denom>0)


def judges(root):
    d=root/'derived'
    if not (d/'F.npz').exists():return
    z=np.load(d/'F.npz')
    ix=np.random.default_rng(42).integers(0,60,(5000,60))
    dims=['semantic_correctness','detail_coverage','factual_reliability','language_fluency']
    rows=[]
    for arm,vs in [('ce',''),('scst','ce'),('combined',''),('shuffled','combined'),('same_text_wrong_image','combined')]:
        for j,k in enumerate(dims):
            x=z[arm][:,j]
            b=z[vs][:,j] if vs else None
            rows.append(table(60,'mean',42,arm,vs,k,'1–5',x.mean(),b.mean() if vs else None,
                              (x-b)[ix].mean(1) if vs else None,'archive replay'))
            if vs:
                for label,v in [('lower',x<b),('same',x==b),('higher',x>b)]:
                    rows.append(table(60,label,42,arm,vs,k,'count',int(v.sum()),status='archive replay'))
            if arm!='same_text_wrong_image':
                c=z[arm+'_cider']
                rho=spearman(x[None,:],c[None,:])[0]
                boot=spearman(x[ix],c[ix])
                r=table(60,'CIDEr-D',42,arm,'',k,'Spearman rho',rho,status='archive replay')
                if np.isfinite(rho):r['lo95'],r['hi95']=np.nanpercentile(boot,[2.5,97.5])
                else:r['value']='';r['status']='constant scores'
                rows.append(r)
    if (d/'F_text.npy').exists():
        pair=np.load(d/'F_text.npy')
        for j,name in enumerate(['original','word_shuffle']):
            rows.append(table(60,'valid',42,name,'','language_fluency','rate',np.isfinite(pair[:,j]).mean()))
        valid=pair[np.isfinite(pair).all(1)]
        if len(valid):
            ix=np.random.default_rng(42).integers(0,len(valid),(5000,len(valid)))
            a,b=valid.T
            rows.append(table(len(valid),'text_only',42,'word_shuffle','original','language_fluency','1–5',
                              b.mean(),a.mean(),(b-a)[ix].mean(1)))
    save(root/'tables/F_judge.csv',rows)



def meal_text(root):
    d=root/'derived'
    corpus=json.loads((d/'meal_text_corpus.json').read_text())
    w=draws(414)
    out=[]
    for arm in ('base','threshold','minimum','original','paired','plain','weighted','supported','rawD','calibrated',
                'h0','h1','h2','QwenF','h0r','h1r'):
        vs={'h0r':'','h1r':'h0r','base':'','rawD':'','plain':'','h0':'','h1':'h0','h2':'h1','QwenF':'h0',
            'weighted':'plain','calibrated':'rawD'}.get(arm,'base')
        for g,label in [('0','all'),('1','1'),('2','2-4'),('5','5+')]:
            key=arm+'-'+g
            if key not in corpus:continue
            before=vs+'-'+g
            pairs=readcsv(d/f'text_{key}.csv')
            if vs:
                baseline=readcsv(d/f'text_{before}.csv')
                assert [r['i'] for r in pairs]==[r['i'] for r in baseline]
            weights=w[:,[int(r['i']) for r in pairs]]
            for k,v in corpus[key].items():
                dist=None
                if k in ('CIDEr-D','ROUGE-L'):
                    a=np.array([float(r[k]) for r in pairs])
                    np.testing.assert_allclose(a.mean(),v,atol=1e-9)
                    if vs:
                        b=np.array([float(r[k]) for r in baseline])
                        dist=weights@(a-b)/weights.sum(1)
                seed=('42' if arm.startswith('h') else '42/123/777' if arm in ['plain','weighted']
                      else '2026/123/777' if arm in ['rawD','calibrated'] else 'archive')
                if arm in ('h0r','h1r'):seed='2027'
                out.append(table(len(pairs),label,seed,arm,vs,k,'raw',v,
                        corpus[before][k] if vs else None,dist,'recomputed on saved outputs'))
    save(root/'tables/BD_text.csv',out)


def individual(root):
    path=root/'derived/seed_residuals.npz'
    if not path.exists():return
    z=np.load(path)
    ix=np.load(root/'derived/A.npz')['edges']
    chains=np.cumsum(np.r_[True,np.diff(ix)!=1])-1
    rows=[]
    for label,weights in [('kcal_MSE',draws(414)),('increment_MAE',draws(len(ix),'chain',chains))]:
        for g,seed in seeds.items():
            for s in seed.split('/'):
                for a,b in [('D','C'),('D','B'),('C','B')]:
                    def e(arm):
                        x=z[s+arm]
                        return x**2 if label=='kcal_MSE' else abs(x[ix+1]-x[ix])
                    x,y=e(a),e(b)
                    rows.append(table(len(x),g,s,a,b,label,'kcal²' if label=='kcal_MSE' else 'kcal',
                                   x.mean(),y.mean(),weights@(x-y)/weights.sum(1)))
    save(root/'tables/A_by_seed.csv',rows)


def coverage(root):
    """Report failures on the complete denominator. Flags can overlap on the same record."""
    result=[]
    for task,n in [('meal',414),('cap',1993)]:
        reference=None
        for path in sorted((root/'derived').glob(task+'_*.csv')):
            data=readcsv(path)
            arm=path.stem.split('_',1)[1]
            if [int(r['i']) for r in data]!=list(range(n)):
                raise ValueError(f'Invalid anonymous coverage: {arm}')
            layout=[int(r['image' if task=='cap' else 'group']) for r in data]
            if reference is not None and layout!=reference:
                raise ValueError(f'Inconsistent sample order: {arm}')
            reference=layout
            def count(key):
                return sum(int(float(r[key])) for r in data) if key in data[0] else ''
            if task=='meal':
                if [layout.count(g) for g in (1,2,5)]!=[78,165,171]:
                    raise ValueError('Inconsistent meal strata')
                seed={'h0':'42','h1':'42','h2':'42','h0r':'2027','h1r':'2027',
                      'plain':'42/123/777','weighted':'42/123/777',
                      'rawD':seeds['quant'],'calibrated':seeds['quant']}.get(arm,'fixed')
                failed=sum(any(float(r[k]) for k in ('parse_failed','schema_failed','inference_failed',
                         'missing_predictions')) for r in data)
                trunc=count('truncation_rate')
            else:
                if len(set(layout))!=1990:
                    raise ValueError('Unexpected number of unique caption images')
                seed=arm.split('_')[1] if '_' in arm else 'fixed'
                failed=count('failed')
                trunc=count('truncated')
            result.append(dict(split='Val',n=n,task=task,arm=arm,seed=seed,unit='records',
                         missing=count('missing_predictions') if task=='meal' else 0,
                         failed=failed,truncated=trunc,empty_record=count('empty_record_rate'),
                         parse_failed=count('parse_failed'),schema_failed=count('schema_failed'),
                         inference_failed=count('inference_failed'),json_valid=count('json_valid_rate'),
                         schema_valid=count('schema_valid_rate'),status='all records retained'))
    if result:save(root/'tables/coverage.csv',result)


def main(root):
    paired_a(root)
    meals(root)
    if (root/'derived/text_corpus.json').exists():caption_tables(root)
    judges(root)
    individual(root)
    if (root/"derived/meal_text_corpus.json").exists():meal_text(root)
    coverage(root)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
