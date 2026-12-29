"""Print differences against the archived corpus scores using the original metric backends."""
from pathlib import Path
import json,os,csv
os.environ['PATH']='/root/autodl-tmp/venvs/java/bin:'+os.environ['PATH']
os.environ['JAVA_TOOL_OPTIONS']='-XX:ActiveProcessorCount=2'
from foodlens.caption_metrics import score_record_texts
root=Path('artifacts/supplement-20261228-120919')
old=Path('../../FoodLens-sync-20261222/foodlens_engineering/artifacts/all-4090-20261223-1233')
read=lambda p:json.loads(p.read_text())
lines=lambda p:list(map(json.loads,p.read_text().splitlines()))
m=read(old/'visual/hybrid/run.json')
print('old',list(m),flush=True)
for x in ('train_config','config'):
 if x in m:
  c=m[x];print(x,c.get('model'), c.get('total_mse_fraction'),c.get('unfreeze_layer4_epoch'),flush=True)
print('old val outputs',[(k,len(lines(old/f'nutrition/{k}.jsonl'))) for k in 'CDEF'],flush=True)
truth={r['dish_id']:r['target'] for r in lines(Path('../data/annotations/val.jsonl'))}
meta=read(root/'metrics/protocol.json')['candidates']
result={x['arm']:x for x in read(root/'metrics/results.json')}
for a in ('S0','S3_rgb','T4_42','A1_pure','Full_C2'):
 p=root/meta[a]['path']
 preds={r['id']:r for r in (lines(p) if p.suffix=='.jsonl' else read(p))}
 new=score_record_texts(truth,preds,metrics=('BLEU-4','METEOR','ROUGE-L','CIDEr-D'))['scores']
 print(a,'text deltas',{k:new[k]-result[a][k] for k in new},flush=True)
