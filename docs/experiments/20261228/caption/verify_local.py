"""Verify the captured test evidence and check the ten-row table. Python 3.11+, stdlib."""
from pathlib import Path
import json, math, csv, hashlib, statistics
here=Path(__file__).resolve().parent
O=here.parents[3]/'outputs/caption-test-p14-20261228-2212'
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
if not __debug__: raise RuntimeError("Enable assertions")
assert sha(here/'plan.json') == sha(O/'plan.json')
assert sha(here/'retest.py') == sha(O/'retest.py')
for line in (O/'SHA256SUMS').read_text().splitlines():
    digest,file=line.split('  ',1)
    assert sha(O/file)==digest,file
plan=read(O/'plan.json')
metrics=plan['metrics']
assert metrics==['BLEU-4','METEOR','ROUGE-L','CIDEr-D']
assert plan['split']=='test' and plan['count']==4938
def digest(suffix):
    values={v for k,v in plan['files'].items() if k.endswith(suffix)}
    assert len(values)==1
    return values.pop()
rgb=digest('/rgb/caption-test.jsonl')
manifest=digest('/caption_manifest.jsonl')
epoch=read(O/'checkpoint-03.json')
assert epoch['progress']['epoch']==26 and epoch['step']==28860
assert epoch['checkpoint']==read(O/'node-03/protocol.json')['checkpoint']==digest('/visual/b/best.pt')
labels=['整图 GRU（基线 A）','网格基线 B','解冻与分类','双编码器','菜名提示','SCST','三模型首选','图文重排','原重排','新重排']
v=[.24307,.32390,.41823,.87121,.96045,1.03843,1.04850,1.05939,1.08207,1.09158]
expected_ids=None
result=[]
protocol=read(O/'node-09/test.json')['protocol']
for idx,label in enumerate(labels,1):
    folder=O/f'node-{idx:02d}'
    test=read(folder/'test.json')
    pred=folder/'prediction.jsonl'
    records=[json.loads(x) for x in pred.read_text(encoding='utf-8').splitlines()]
    ids={r['id'] for r in records}
    if expected_ids is None: expected_ids=ids
    assert ids==expected_ids==set(test['per_sample'])
    assert test['samples']==len(ids)==len(records)==4938 and test['protocol']==protocol
    assert test['missing']==0 and not test['prediction_extras']
    assert all(r.get('status','ok')=='ok' for r in records)
    truncated=sum(bool(r.get('truncated')) for r in records)
    assert test.get('truncated',truncated)==truncated
    assert math.isclose(statistics.fmean(r['CIDEr-D'] for r in test['per_sample'].values()),test['scores']['CIDEr-D'],abs_tol=1e-12,rel_tol=0)
    if 3<=idx<=8:
        sealed=read(folder/'sealed.json')
        verified=read(folder/'verified.json')
        assert sealed['rgb']==rgb and sealed['plan']==sha(O/'plan.json') and sealed['prediction']==sha(pred)
        assert verified['test']==sha(folder/'test.json') and verified['seal']==sha(folder/'sealed.json')
        assert round(plan['nodes'][str(idx)]['validation']['CIDEr-D'],5)==v[idx-1]
        if idx in (7,8): assert sha(pred)==plan['files'][plan['nodes'][str(idx)]['cached_prediction']]
        source='权重补推并评分' if idx<=6 else '归档预测补评分'
    else:
        orig=read(folder/'archive.json')
        assert orig['rgb']==rgb and orig['manifest']==manifest
        assert sha(pred) in orig['files'].values() and sha(folder/'test.json') in orig['files'].values()
        source='已有测试记录'
    result.append([idx,label,4938,*[format(test['scores'][m],'.5f') for m in metrics],source,truncated,format(v[idx-1],'.5f')])
assert all(float(a[6])<float(b[6]) for a,b in zip(result,result[1:]))
headers=['序号','节点','测试图数',*metrics,'测试结果来源','计入的截断条数','原图验证集 CIDEr-D（1993 条）']
with (here/'FoodLens-10-nodes.csv').open(encoding='utf-8-sig',newline='') as f:
    assert list(csv.reader(f)) == [headers] + [list(map(str,row)) for row in result]
for r in result: print(*r)
print('OK',len(result),'x',len(expected_ids),'records, matching protocol and CIDEr-D')
