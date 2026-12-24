"""Build and audit entity proxy; check metric correctness on real fixed inputs."""
import os
from pathlib import Path
import json,sys,random
ROOT=Path(__file__).resolve().parent
if not (ROOT/"source"/"foodlens").is_dir(): raise RuntimeError("Run prepare.py and use the generated scripts in artifacts")
sys.path.insert(0,str(ROOT))
import baseline_runner as B
H=B.H;torch=B.torch
from reward_metrics import build_entities,Entities,Clip,supplemental,dump,sha
def main():
 torch.set_num_threads(2);H.runtime('cuda','bf16',True)
 train=H.CaptionManifestDataset(H.MANIFEST,H.DATA,split='train')
 entities=build_entities(train.rows,ROOT/'entities.json',H.sha(H.MANIFEST))
 assert entities.pair('chicken rice','chicken rice')['f1']==1
 assert entities.pair('chicken chicken rice','chicken rice')['f1']==1
 assert abs(entities.pair('chicken rice carrot','chicken rice broccoli')['f1']-2/3)<1e-10
 assert entities.pair('','chicken rice')['f1']==0
 assert entities.pair('','')['f1']==0
 assert entities.extract('cilantro')==entities.extract('coriander')
 assert entities.extract('carrots')==entities.extract('carrot')
 assert not entities.extract('a white plate and an orange bowl')
 assert not entities.extract('sweet wedges on sticks in a cup')
 assert entities.extract('white bean sprouts')==entities.extract('bean sprouts')
 assert entities.extract('fried egg')==entities.extract('egg')
 audit=[{'id':r['id'],'caption':r['caption'],'entities':sorted(entities.extract(r['caption']))} for r in random.Random(31415).sample(train.rows,40)]
 coverage=sum(bool(entities.extract(r['caption'])) for r in train.rows)/len(train)
 assert coverage>.9,'Insufficient entity reference coverage'
 clip=Clip(os.environ["FOODLENS_CLIP"])
 rows=[json.loads(x) for x in (ROOT.parent/'b-scst-screen-v1/validation_subset.jsonl').read_text().splitlines()][:32]
 features=clip.paths(rows,H.DATA);texts=[r['caption'] for r in rows]
 scores=clip.score(features,texts);scores2=clip.score(features,texts)
 assert torch.equal(torch.tensor(scores),torch.tensor(scores2))
 shuffled=clip.score(features,texts[1:]+texts[:1])
 assert float(scores.mean())>float(shuffled.mean()),'CLIP sanity check: matching references should beat shuffled references on average'
 assert all(not p.requires_grad for p in clip.model.parameters())
 missing=supplemental(entities,clip,rows,{},features)
 assert missing['summary']['samples']==32 and missing['summary']['missing']==32
 assert missing['summary']['entity_macro_F1']==0 and missing['summary']['CLIPScore']==0
 result={'passed':True,'train_reference_entity_coverage':coverage,'concept_count':len(set(entities.mapping.values())),
 'phrase_count':len(entities.mapping),'matching_reference_CLIPScore':float(scores.mean()),'shuffled_reference_CLIPScore':float(shuffled.mean()),
 'entity_checks':['identity','duplicate invariance','partial overlap','empty denominator','synonym','plural','container colour exclusion'],
 'metric_checks':['CLIP frozen','CLIP deterministic','matched-vs-shuffled image-text sanity','all missing predictions kept in denominator'],
 'training_audit':audit}
 dump(ROOT/'preflight.json',result)
 print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
