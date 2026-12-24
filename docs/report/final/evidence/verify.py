"""仅依赖 Python 标准库。核对既有统计，不训练模型，不读取图像。"""
from pathlib import Path
import csv, json, math, re

here = Path(__file__).resolve().parent
def read(file):
    return (here/file).read_text(encoding="utf-8-sig")
def rows(file):
    return list(csv.DictReader(read(file).splitlines()))
def obj(file):
    return json.loads(read(file))
def eq(x, y):
    if not math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError((x, y))

test = rows("results.csv")
valid = rows("validation.csv")
eq(len(test), 85)
eq(len(valid), 89)
report = read("../FoodLens.md")
def check_in_report(s):
    if s not in report:
        raise ValueError(s)
def table(n):
    block = report.split("**表 "+str(n)+"　")[1].split("\n\n")[1]
    return [[c.strip().replace("**","") for c in l.strip("|").split("|")] for l in block.splitlines()[2:]]
def compare(a,b):
    if list(a)!=list(b):
        raise ValueError((a,b))

for r in test:
    if r["绝对差"] and r["参照"] and r["本轮"]:
        eq(float(r["本轮"])-float(r["参照"]),r["绝对差"])
    if r["相对变化（比例）"] and float(r["参照"]):
        eq(float(r["绝对差"])/float(r["参照"]),r["相对变化（比例）"])
systems = {}
for r in test:
    systems.setdefault(r['比较'],{})[r['原始字段']]=r
food=systems["营养全量"]
keys=['BLEU-4','METEOR','ROUGE-L','CIDEr-D']
def metrics(k,side):
    return [f'{float(systems[k][f][side]):.5f}' for f in keys]
for i,(k,side) in enumerate([('上版单模型 → 本轮单模型','参照'),('上版单模型 → 本轮单模型','本轮'),('本轮单模型 → 同模型加重排','本轮'),('上版完整 → 本轮完整','参照'),('上版完整 → 本轮完整','本轮')]):
    compare(metrics(k,side),table(6)[i][1:])
for i,side in enumerate(['参照','本轮']):
    compare(metrics('营养全量',side),table(16)[3+i][1:])
    tp,fp,fn=[int(float(food[a][side])) for a in ('tp','fp','fn')]
    eq(2*tp/(2*tp+fp+fn),food['name_micro_f1'][side])
    eq(tp+fn,1766)
    print(side,'TP/FP/FN',tp,fp,fn,'Micro F1',format(2*tp/(2*tp+fp+fn),'.5%'))
for i,m in enumerate(['weight_union','weight_matched','total_weight_g','total_calories_kcal','protein_g','fat_g','carbohydrate_g']):
    vals=[f'{float(food[m+"."+k][side]):,.2f}' for k in ['mae','mse'] for side in ['参照','本轮']]
    compare(vals,table(14)[i][1:5])
for i,r in enumerate(rows('comparison414.csv')):
    compare([r['valid_empty'],r['invalid'],f"{float(r['name_micro_f1']):.2%}",f"{float(r['total_calories_kcal_mae']):.2f}"],table(9)[i][2:])
for model,best in [('a',24),('b',21)]:
    hist=[json.loads(r) for r in read('epochs-'+model+'.jsonl').splitlines()]
    low=min(hist,key=lambda r:r['val_loss'])
    peak=max(hist,key=lambda r:r['selection'])
    eq(peak['epoch'],best)
    eq(low['epoch'],11 if model=='b' else 29)
    print(model,'最低验证损失轮次',low['epoch'],'自由生成峰值轮次',peak['epoch'])

dev=obj('validation-diagnostics.json')
for i,k in enumerate(['previous','strict','recall','final']):
    r=dev['complexity'][k]['all']
    eq(r['micro_f1'],2*r['tp']/(2*r['tp']+r['fp']+r['fn']))
    compare([f'{r[a]:,}' for a in ['tp','fp','fn']]+[f"{r['micro_f1']:.2%}",f"{r['kcal_mse']:,.2f}"],table(11)[i][1:])
eq(dev['quantity']['pairs'],1159)
diag=obj('diagnostics.json')
delta=diag['caption_cider_changes']['full']
eq(delta['lower']+delta['tied']+delta['higher'],4938)
eq(delta['median'],0)
sel=obj('selection.json')['results']
eq(sel['nutrition']['n'],414)
check_in_report(f"{sel['caption']['scores']['CIDEr-D']:.5f}")
grams=diag['ingredients']
groups=['one','two_to_four','five_plus']
new=[grams[g]['n'] for g in groups]
val=[dev['complexity']['final'][g]['n'] for g in groups]
m=[grams[g]['final']['kcal_mae'] for g in groups]
eq(sum(val),414)
eq(sum(new),506)
for i,g in enumerate(groups):
    r=grams[g]
    compare([str(r['n'])]+[f"{r[k]['micro_f1']:.2%}" for k in ['previous','final']]+[f"{r[k]['kcal_mae']:.2f}" for k in ['previous','final']],table(15)[i][1:])
mae=sum(n*x for n,x in zip(new,m))/sum(new)
eq(mae,food['total_calories_kcal.mae']['本轮'])
weighted=sum(n*x for n,x in zip(val,m))/sum(val)
share=new[-1]*m[-1]/(mae*sum(new))
for valtext in [f'{weighted:.2f}',f'{share:.1%}',f'{m[-1]/m[0]:.2f}',f'{sel["nutrition"]["totals"]["total_calories_kcal"]["mae"]-weighted:.2f}']:
    check_in_report(valtext)
print('热量 MAE',mae,'重加权 MAE',weighted,'复杂餐品误差占比',share)
judge=obj('judge-summary.json')
eq(judge['valid']['full'],60)
check_in_report(f"{judge['cider_spearman']['full']['detail_coverage']:.3f}")
print('通过。复核范围为归档汇总表的数值、派生统计和报告对应字段，未重新执行推理或估计置信区间。')


for j,group in enumerate(('quantity','replication')):
    for i,z in enumerate(dev[group]['control_to_difference'].values()):
        expected=f"{list(dev[group]['mse']['direct'].values())[i]:,.2f}" if j==0 else "—"
        assert table(12)[5*j+i][2]==expected
        a,b=z['interval']
        fmt=lambda x:f'{x:+,.2f}'.replace('-','−')
        compare([f"{z['baseline']:,.2f}",f"{z['proposed']:,.2f}",f"{z['relative']:+.2%}".replace('-','−'),f'[{fmt(a)}, {fmt(b)}]'],table(12)[5*j+i][3:])
import statistics
pts=rows('carrot.csv')
eq(len(pts),30)
x=[float(list(r.values())[2]) for r in pts]
m=statistics.median(x)
eq(m,28.4)
eq(statistics.mean(abs(a-m) for a in x),11.49)
print('通过。已核对 10 行消融表及 30 对新增胡萝卜的标注增量。')

from hashlib import sha256
manifest=obj("provenance.json")
assert manifest["selection_sha256"]==sha256((here/"selection.json").read_bytes()).hexdigest()
assert manifest["configuration"]["meal"]["total_weights"] == [0.35,0.65]
assert manifest["configuration"]["meal"]["policy"]=="base_recall"
assert dev["seed"]==42 and dev["bootstrap"]==5000 and dev["block_size"]==10
for key in ("quantity","replication"):
    assert dev[key]["pairs"]==1159
for key,field in enumerate(['weight_union','weight_matched','total_weight_g','total_calories_kcal','protein_g','fat_g','carbohydrate_g']):
    z=food[field+'.mse']
    a,b=(float(z['差值'+where+'界95%']) for where in ('下','上'))
    compare([f'[{fmt(a)}, {fmt(b)}]'],[table(14)[key][-1]])
for f in ('total_weight_g','total_calories_kcal'):
    z=food[f+'.mae']
    a,b=(float(z['差值'+where+'界95%']) for where in ('下','上'))
    check_in_report(f'[{fmt(a)}, {fmt(b)}]')
for a,b,mae,gap,err in [(59.5,118.5,20,59,0),(59.5,78.5,20,19,40)]:
    eq((abs(a-39.5)+abs(b-98.5))/2,mae)
    eq(b-a,gap)
    eq(abs(gap-59),err)
kcal=dev["quantity"]["mse"]
a,b,c=[kcal[k]["total_calories_kcal"] for k in ("direct","control","difference")]
for v in [a-b,b-c]:check_in_report(f'{v:.2f}')
print("通过。已核对冻结记录、假设预测的误差、验证集热量 MSE 的两次变化与表 14 各区间。")

for j,fam in enumerate(['quant','rep']):
    for i,item in enumerate(obj('increments/added-portions.json')[fam].values()):
        p=2 if i<2 else 3
        fmt0=lambda x:f'{x:.{p}f}'
        fmts=lambda x:f'{x:+.{p}f}'.replace('-','−')
        a,b=item['interval']
        compare([fmt0(item['control']),fmt0(item['trained']),fmts(item['change']),f'[{fmts(a)}, {fmts(b)}]'],table(13)[5*j+i][2:])
print("通过。已核对表 13 的 10 行增量误差与区间。")
