"""Re-render the validation tables from the delivered CSVs, with no accelerator."""
import csv
import json
from itertools import product
from pathlib import Path
import argparse
import re
from statistics import mean,stdev

F1='name_micro_f1'
U='weight_union_mae'
K='kcal_mae'
MEALS=['weight','kcal','protein','fat','carbohydrate']
TX=['BLEU-4','METEOR','ROUGE-L','CIDEr-D']


def read(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def table(cols,records):
    def row(v):
        assert len(cols)==len(v), v
        return '| '+' | '.join(map(str,v))+' |'
    return '\n'.join([row(cols),row(['---']+['---:']*(len(cols)-1)),*[row(r) for r in records]])


def fmt(x, digits=2, scale=1):
    return f'{float(x)*scale:.{digits}f}' if x not in (None,'') else '—'


def build(root):
    m=root/'metrics'
    results={r['arm']:r for r in read(m/'results.csv')}
    CI={(r['arm'],r['vs'],r['metric']):r for r in read(m/'bootstrap.csv')}
    ss={(r['arm'],r['metric']):r for r in read(m/'seed_summary.csv')}
    train=sorted(read(root/'transfer/training.csv'),key=lambda r:(r['arm'],int(r['seed'])))
    bench=json.loads((root/'bench_gpu/timings.json').read_text(encoding='utf8'))['systems'] if (root/'bench_gpu/timings.json').exists() else []
    d={}
    def val(a,k,dec=2):
        return fmt(results[a][k],dec,100 if k.startswith('name_') else 1)
    def ms(a,k,dec=2):
        r=ss[a,k]
        return ' ± '.join(fmt(r[s],dec,100 if k.startswith('name_') else 1) for s in ['mean','std'])
    def ci(a,b,k,dec=2):
        sign=1
        if (a,b,k) not in CI:
            a,b=b,a
            sign=-1
        r=CI[a,b,k]
        v,l,h=[float(r[s])*(100 if k.startswith('name_') else 1) for s in ['delta','lo95','hi95']]
        if sign==-1:
            v,l,h=-v,-h,-l
        return f'{v:+.{dec}f} [{l:+.{dec}f}, {h:+.{dec}f}]'
    def label(a):
        if a.startswith(('Enc_','S4_')):
            return a.replace('_mean',' 均值').replace('_avg',' 融合')
        return a.removesuffix('_mean')
    def contrasts(pairs,cols,heads,dec=2):
        return table(['前者减后者']+heads,[[f'{label(a)} − {label(b)}',
                    *[ci(a,b,k,dec) for k in cols]] for a,b in pairs])
    def paired(a,dec=2):
        return val(a,F1,dec)+' / '+val(a,U,dec)
    def basic(keys):
        return table(['方案','P %','R %','Micro F1 %','Macro F1 %','TP / FP / FN','匹配 MAE','并集 MAE','整重 MAE','热量 MAE','热量 MSE'],
          [[a,*[val(a,k) for k in ('name_micro_precision','name_micro_recall',F1,'name_macro_f1')],
            ' / '.join(results[a][k] for k in ('tp','fp','fn')), *[val(a,k) for k in ('weight_matched_mae',U,'weight_mae',K,'kcal_mse')]] for a in keys])
    groups=['1','2','3','4','12','34','123','124','134','234','1234','13','14','23','24']
    d['visual']=table(['编号','保留分支','纯阈值','纯阈值＋五路','保底无辅助','保底＋五路'],
              [[f'A{i}',' + '.join('V'+n for n in g),*[paired(f'A{i}_{j}',3) for j in ['pure','five','visual','system']]]
                 for i,g in enumerate(groups,1)])
    d['visual_ci']=contrasts([('A2_pure','A1_pure'),('A5_pure','A2_pure'),('A4_pure','A3_pure'),
         ('A4_pure','A11_pure'),('A6_visual','A11_visual'),('A4_visual','A11_visual'),('A4_system','A11_system'),
         ('A15_system','A11_system')],[F1,U],['Δ F1 百分点','Δ 并集 MAE g'],3)
    d['views']=table(['训练 → 推理视角','42','123','777','单模型均值 ± SD，F1 %','单模型均值 ± SD，并集 g','融合后'],
      [[label,*[paired(a+'_'+seed) for seed in ['42','123','777']],ms(a,F1),ms(a,U),paired(avg)] for label,a,avg in [
        ('V3 2 → 2','V3','A3_visual'),('V3 2 → 4','V3_on4','V3_on4_avg'),
        ('V4 4 → 2','V4_on2','V4_on2_avg'),('V4 4 → 4','V4','A4_visual')]])
    if 'Enc_dual_avg' in results:
        d['enc']=table(['输入','42','123','777','F1 % 均值 ± SD','并集 g 均值 ± SD','先融合再评价'],
          [[label,*[paired(a+'_'+str(seed)) for seed in (42,123,777)],ms(a,F1),ms(a,U),paired(a+'_avg')]
           for a,label in [('Enc_sig','仅 SigLIP2'),('Enc_dual','双编码器')]])
        d['enc_ci']=contrasts([('Enc_dual_'+j,'Enc_sig_'+j) for j in ['42','123','777','mean','avg']],
                            [F1,U],['Δ F1 百分点','Δ 并集 MAE g'],3)
    bnames=['B0','B1',*['B2_'+s for s in 'CDEF'],'B3',*['B4_'+s for s in 'CDEF'],'B5']
    denom=[0,1,1,1,1,1,4,2,2,2,2,5]
    d['b']=table(['组合','分母','四路视觉','仅 V4','四路固定分母 5','V4 固定分母 5'],
       [[b,n,paired('Full_'+b,3),paired('V4_'+b,3),
         *[paired(fam+'_'+b+'_div5',3) if n not in (0,5) else '同主列' for fam in ['Full','V4']]] for b,n in zip(bnames,denom)])
    d['c']=table(['组合','投票','中位数','四路 F1 %','四路匹配 g','四路并集 g','V4 F1 %','V4 匹配 g','V4 并集 g'],
         [[f'C{i}','开' if i%2 else '关','开' if i>=2 else '关',*[val(f'{fam}_C{i}',k,3) for fam,k in product(['Full','V4'],[F1,'weight_matched_mae',U])]]
           for i in range(4)])
    d['gen_ci']=contrasts([(f'{fam}_{a}',f'{fam}_{b}') for fam in ['Full','V4'] for a,b in
            [('B1','B0'),('B3','B0'),('B5','B0'),('C1','C0'),('C2','C0'),('C3','C1')]],
            [F1,U],['Δ F1 百分点','Δ 并集 MAE g'],3)
    d['singleq']=contrasts([(f'{fam}_B3',f'{fam}_B2_{s}') for fam,s in product(['Full','V4'],'CDEF')],
                            [F1,U],['Δ F1 百分点','Δ 并集 MAE g'],3)
    T=[f'T{i}' for i in range(7)]
    d['tmean']=table(['组别','Micro F1 %','Macro F1 %','匹配 MAE g','并集 MAE g','重量 MAE g','热量 MAE kcal','热量 MSE kcal²'],
           [[a,*[ms(a,k) for k in [F1,'name_macro_f1','weight_matched_mae',U,'weight_mae',K,'kcal_mse']]] for a in T])
    d['tsingle']=table(['组','种子','最佳 / 停止轮','F1 %','并集 g','热量 kcal','训练 / 全轮 s','训练峰值 MiB','414 图推理 s'],
       [[r['arm'],r['seed'],r['best']+' / '+r['epochs'],fmt(r['best_f1'],2,100),fmt(r['best_union']),
         val(r['arm']+'_'+r['seed'],K),fmt(r['train_s'])+' / '+fmt(r['wall_s']),fmt(r['peak_mib'],1),fmt(r['rgb_s'],3)] for r in train])
    d['tci']=contrasts([(f'T{i}_mean',f'T{j}_mean') for i,j in [(1,0),(2,1),(3,1),(4,2),(4,1),(4,0),(1,5),(4,5),(6,4)]],
                        [F1,U,K],['Δ F1 百分点','Δ 并集 MAE g','Δ 热量 MAE kcal'])
    def avg(a,k):
        v=[float(r[k])*(100 if 'f1' in k or k=='early5' else 1) for r in train if r['arm']==a]
        return f'{mean(v):.2f} ± {stdev(v):.2f}'
    d['early']=table(['组别','第 1 轮 F1 %','第 3 轮','第 5 轮','前 5 轮平均','最佳轮次','停止轮次'],
          [[a,*[avg(a,k) for k in ['f1_1','f1_3','f1_5','early5','best','epochs']]] for a in T])
    sys=['S0','S1','S2','S3','S4_42','S4_123','S4_777']
    d['systems']=basic(sys)
    d['sci']=contrasts([('S1','S0'),('S2','S1'),('S2','S0'),('S3','S2'),('S3','S0'),
        ('S4_mean','S3'),('S4_42','S3'),('S4_123','S3'),('S4_777','S3')],[F1,U,K],['Δ F1 百分点','Δ 并集 MAE g','Δ 热量 MAE kcal'],3)
    d['stext']=table(['组别']+TX,[[a,*[val(a,k,5) for k in TX]] for a in sys]+
            [[a+' 三种子',*[ms(a,k,4) for k in TX]] for a in T])
    d['t4vote']=table(['视觉输入','原 B5','T4 替换后 F1 %','替换后并集 g','Δ F1 百分点','Δ 并集 MAE g'],
          [[f,paired(f+'_B5',3),ms(f+'_B5T4',F1,3),ms(f+'_B5T4',U,3),ci(f+'_B5T4_mean',f+'_B5',F1,3),
            ci(f+'_B5T4_mean',f+'_B5',U,3)] for f in ['Full','V4']])
    d['stotals']=table(['字段','S0 MAE','S3 MAE','Δ MAE [95% CI]','S0 MSE','S3 MSE','Δ MSE [95% CI]'],
       [[label,*[q for k in [base+'_mae',base+'_mse'] for q in (val('S0',k),val('S3',k),ci('S3','S0',k))]]
        for label,base in zip(['整餐重量','热量','蛋白质','脂肪','碳水'],MEALS)])
    if bench:
        br=[]
        for r in bench:
            a=r['system']
            cmp=json.loads((root/f'bench_gpu/{a}.comparison.json').read_text(encoding='utf8'))
            br.append([a,' / '.join(fmt(x,3) for x in r['seconds']),fmt(r['median_ms_per_image']),fmt(r['peak_allocated_bytes']/2**30),
                       f"{cmp['same_ingredient_sets']}/32",f"{cmp['exact_records']}/32",fmt(cmp['max_abs_totals']['total_calories_kcal'])])
        d['bench']=table(['系统','三遍耗时 s','摊销 ms/图','峰值 GiB','食材集合相同','整条 JSON 相同','热量最大差 kcal'],br)
    fresh=json.loads((root/'fresh_rgb/timings.json').read_text(encoding='utf8'))['systems']
    fr=[]
    for r in fresh:
        a=r['system']
        v=json.loads((root/f'fresh_rgb/{a}.comparison.json').read_text(encoding='utf8'))
        fr.append([a+'_rgb',r['samples'],fmt(r['seconds'][0],3),v['same_ingredient_sets'],v['exact_records'],
                   *[val(a+'_rgb',k,3) for k in [F1,U,K,'kcal_mse']]])
    d['fresh']=table(['从原图推理','图数','本机 s','清单相同','整条相同','F1 %','并集 g','热量 MAE','热量 MSE'],fr)
    d['fresh_ci']=contrasts([('S3_rgb','S3'),('S3_rgb','S0'),('S4_123_rgb','S4_123'),('S4_123_rgb','S3_rgb')],
                            [F1,U,K],['Δ F1 百分点','Δ 并集 MAE g','Δ 热量 MAE kcal'],3)
    def natural(z):
        return [int(x) if x.isdigit() else x for x in re.split(r'(\d+)',z)]
    keys=sorted(results,key=natural)
    d['n']=str(len(keys))
    d['m']=str(len(set((a,b) for a,b,k in CI)))
    d['p']=str(len(CI))
    d['coverage']=table(['字段','最小值','最大值','非零的配置数'],[[name,min(v),max(v),sum(x>0 for x in v)] for k,name in [
         ('missing_predictions','缺失'),('parse_failed','解析失败'),('schema_failed','Schema 失败'),
         ('inference_failed','推理失败'),('truncated','截断'),('empty_records','空清单')] for v in [[int(results[a][k]) for a in keys]]])
    d['detail1']=table(['配置','P %','R %','F1 %','Macro %','TP','FP','FN','匹配 MAE','匹配 MSE','并集 MAE','并集 MSE'],
        [[a,*[val(a,k,3) for k in ['name_micro_precision','name_micro_recall',F1,'name_macro_f1']],
          *[results[a][k] for k in ['tp','fp','fn']],*[val(a,k,3) for k in ['weight_matched_mae','weight_matched_mse',U,'weight_union_mse']]] for a in keys])
    d['detail2']=table(['配置','整重 MAE / MSE','热量 MAE / MSE','蛋白质 MAE / MSE','脂肪 MAE / MSE','碳水 MAE / MSE'],
        [[a,*[' / '.join(val(a,k+'_'+j,3) for j in ('mae','mse')) for k in MEALS]] for a in keys])
    d['detail3']=table(['配置','JSON %','Schema %','缺失','解析失败','结构失败','推理失败','截断','空清单']+TX,
        [[a,*[fmt(results[a][k],1,100) for k in ['json_valid_rate','schema_valid_rate']],
          *[results[a][k] for k in ['missing_predictions','parse_failed','schema_failed','inference_failed','truncated','empty_records']],
          *[val(a,k,5) for k in TX]] for a in keys])
    d['seed_ci']=table(['组别','种子','Δ F1 百分点','Δ 并集 MAE g','Δ 热量 MAE kcal'],
       [[f'T{i} − T{j}',seed,*[ci(f'T{i}_{seed}',f'T{j}_{seed}',k) for k in [F1,U,K]]]
        for i,j in [(1,0),(2,1),(3,1),(4,2),(4,1),(4,0),(1,5),(4,5),(6,4)] for seed in [42,2027,3407]])
    return d


def rgb_differences(root):
    rows=[]
    for arm in ['S3','S4_123']:
        def load(folder):
            return [json.loads(s) for s in (root/folder/(arm+'.jsonl')).read_text(encoding='utf8').splitlines()]
        cached, rgb=load('fusion/predictions'), load('fresh_rgb')
        assert len(cached)==len(rgb)==414
        def items(rec):
            return {e['name']:e['weight_g'] for e in rec['items']}
        for prev, new in zip(cached,rgb,strict=True):
            assert prev['id']==new['id']
            a,b=prev['record'],new['record']
            x,y=items(a),items(b)
            rows.append(dict(arm=arm,id=new['id'],exact_record=int(a==b),same_set=int(x.keys()==y.keys()),
                  only_in_cache=' | '.join(sorted(x.keys()-y.keys())),only_in_rgb=' | '.join(sorted(y.keys()-x.keys())),
                  max_abs_item_g=round(max([abs(x.get(k,0)-y.get(k,0)) for k in x.keys()|y.keys()] or [0]),2),
                  **{'delta_'+k:round(b[k]-a[k],2) for k in a if k!='items'}))
        ref=json.loads((root/'fresh_rgb'/(arm+'.comparison.json')).read_text(encoding='utf8'))
        assert sum(z['exact_record'] for z in rows if z['arm']==arm)==ref['exact_records']
        assert sum(z['same_set'] for z in rows if z['arm']==arm)==ref['same_ingredient_sets']
    with (root/'fresh_rgb/differences.csv').open('w',newline='',encoding='utf-8-sig') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render(root):
    import markdown
    data=build(root)
    rgb_differences(root)
    for name in ['REPORT','DEFENSE_SUMMARY']:
        src=root/'provenance'/(name+'.template.md')
        txt=src.read_text(encoding='utf8')
        txt=re.sub(r'\{\{(\w+)\}\}',lambda m:data[m[1]],txt)
        (root/(name+'.md')).write_text(txt,encoding='utf8')
        body=markdown.markdown(txt,extensions=['tables','fenced_code','toc','sane_lists'])
        body=body.replace('<table>','<div class="table"><table>').replace('</table>','</table></div>')
        for doc in ['DEFENSE_SUMMARY','REPORT']:
            body=body.replace('href="'+doc+'.md"', 'href="'+doc+'.html"')
        css="""body{font-family:system-ui,'Microsoft YaHei',sans-serif;color:#142f40;line-height:1.8;margin:auto;max-width:1170px;padding:40px 5%;background:white}
h1{line-height:1.35;font-size:2.25em} h2{border-top:2px solid #087969;padding-top:24px;margin-top:56px}h3,a,strong{color:#006b61}
img{display:block;width:100%;max-width:1010px;margin:26px auto;border:1px solid #dce5e9}
.table{overflow:auto;max-height:76vh;border-bottom:1px solid #c4d6db}table{font-size:.89rem;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{padding:7px 12px;border-bottom:1px solid #dce5e9;text-align:left}th{color:white;background:#183b4c;position:sticky;top:0;z-index:1}
tr:nth-child(even){background:#f2f7f7}tr:hover{background:#e4f3ee}blockquote{background:#e8f6f2;border-left:4px solid #087969;margin:22px 0;padding:1px 22px}
code{overflow-wrap:anywhere}p{max-width:88ch}a{text-decoration-thickness:1px;text-underline-offset:4px}.toc ul{list-style:none;padding-left:1.2em}
@media print{.table{max-height:none;overflow:visible}table{font-size:7pt}th,td{padding:3px}img,tr{break-inside:avoid}h2{break-after:avoid}body{padding:0}}"""
        (root/(name+'.html')).write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FoodLens · '+name+'</title><style>'+css+'</style><body>'+body+'</body></html>',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    render(p.parse_args().root)
