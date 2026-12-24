"""Rebuild paired-label results and verify the frozen ablation from the course training annotation.
Use python -X utf8 evidence/check_pairs.py [path to the original train.jsonl].
"""
from pathlib import Path
import csv,json,hashlib,sys,statistics,collections
from decimal import Decimal as D
here=Path(__file__).resolve().parent
data=Path(sys.argv[1]) if len(sys.argv)>1 else next((a/'data/annotations/train.jsonl' for a in here.parents if (a/'data/annotations/train.jsonl').is_file()),Path('data/annotations/train.jsonl'))
def read(k):return json.loads((here/k).read_text('utf8'))
sha=hashlib.sha256(data.read_bytes()).hexdigest()
assert sha==read('selection.json')['data']['train']
rows=[json.loads(l,parse_float=D) for l in data.read_text('utf8').splitlines()]
assert len(rows)==2338 and all(x['split']=='train' for x in rows)
def items(r):return {(x['name'],x['weight_g']) for x in r['target']['items']}
def wt(i):return D(rows[i-1]['target']['total_weight_g'])
def kcal(i):return D(rows[i-1]['target']['total_calories_kcal'])
pairs={}
for i,(x,y) in enumerate(zip(rows,rows[1:]),1):
    a,b=items(x),items(y)
    if a and a < b and wt(i)<wt(i+1):pairs[i]=b-a
indices=[i for i,e in pairs.items() if len(e)==1 and next(iter(e))[0]=='carrot']
covered=set(pairs)|{j+1 for j in pairs}
shared=set(pairs)&{j+1 for j in pairs}
chains=[]
for i in pairs:
    if i-1 in pairs:continue
    j=i
    while j in pairs:j+=1
    chains.append(j-i)
assert len(covered)==1756 and len(shared)==562 and len(chains)==597
assert sum(len(v)==1 for v in pairs.values())==754
assert len(pairs)==1159 and len(indices)==30
print('训练集 SHA-256',sha)
print('训练记录 2338，相邻配对 1159，覆盖 1756 条，共享 562 条。仅增一项 754 对，新增多项 405 对。')
print('各链所含相邻边数及链数',sorted(collections.Counter(chains).items()))
for i,diff in [(46,'59.0'),(47,'620.0'),(1695,'5.8'),(31,'73.7'),(303,'39.0')]:
    assert kcal(i+1)-kcal(i)==D(diff)
    a,b=rows[i-1:i+1]
    print(i,i+1,a['dish_id'],b['dish_id'],f'整餐重量差 {wt(i+1)-wt(i)} g，热量差 {diff} kcal。')
diff=[kcal(i+1)-kcal(i) for i in indices]
grams=[next(iter(pairs[i]))[1] for i in indices]
def stats(x):
    m=statistics.median(x)
    return [min(x),max(x),m,statistics.mean(abs(v-m) for v in x)]
assert stats(diff)==[D('5.8'),D('73.7'),D('28.4'),D('11.49')]
assert stats(grams)[:3]==[D('14'),D('147.9'),D('63.6')]
for k,v in [('胡萝卜克重（g）',grams),('整餐热量差（kcal）',diff)]:
    print(k,'最小值、最大值、中位数、以中位数作为常数的平均绝对误差',*[f'{t:.2f}' for t in stats(v)])
sd=statistics.stdev(kcal(i) for i in range(1,len(rows)+1))
print('热量字段样本标准差',f'{sd:.6f}','首对中 59 kcal 对应的标准化差值',f'{D(59)/sd:.6f}')
mismatch=sum(abs(sum(t[1] for t in e)-wt(i+1)+wt(i))>D('0.1') for i,e in pairs.items())
assert mismatch==411
print('新增克重和与整餐重量差相差超过 0.1 g 的图对数',mismatch)
print('以上是相邻标注的描述性统计。以下为归档验证集的消融结果。')
def points():
    return [[str(i),str(grams[j]),str(diff[j])] for j,i in enumerate(indices)]
if (here/'carrot.csv').exists():
    assert list(csv.reader((here/'carrot.csv').read_text('utf-8-sig').splitlines()))[1:]==points()
diag=read('validation-diagnostics.json')
for k in ['quantity','replication']:
    block=diag[k]
    assert block['pairs']==len(pairs)
    for f,x in block['control_to_difference'].items():
        u,v=block['mse']['control'][f],block['mse']['difference'][f]
        assert abs(v-u-x['delta'])<1e-8 and abs((v-u)/u-x['relative'])<1e-8
        print(k,f,f'{u:,.2f}',f'{v:,.2f}',f"{x['relative']:+.2%}",*(f'{q:+.2f}' for q in x['interval']))
