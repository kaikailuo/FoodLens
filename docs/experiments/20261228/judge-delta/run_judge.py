"""Run the frozen visual Judge on the final system. Compare with old outputs on the same GPU."""
import os,sys,time,hashlib,subprocess,json
from datetime import datetime,timezone
from pathlib import Path
from collections import Counter
from foodlens.judge import JudgeConfig, LocalJudge, prepare_candidates,run_judge, DIMENSIONS,RUBRIC
from foodlens.runtime import write_json,write_jsonl
from foodlens.data import read_jsonl
from scripts.ensemble import sha

def read(p): return json.loads(p.read_text())
def stamp(*a):print(datetime.now(timezone.utc).isoformat(),*a,flush=True)
assert __debug__
N,F,R,Q,D,O=(Path(os.environ[k]) for k in ('N','F','R','Q','DATA','O'))
lock=F/'judge/locked.jsonl'
cfg=R/'judge/judge.json'
old=N/'phrases/full/balanced.jsonl'
new=Q/'candidate.jsonl'
for p,digest in [(cfg,'e0b4f30131abdab6ea26649ea156f16620c563b2814786d005e77a436095f7ea'),
                 (lock,'220ef0015574fb53ede2ddc280440c13084f17747d3d55e370848a53a2b7dcba'),
                 (old,'4d0d9218cef6a4ae987ac836831c79f2f4770087c8faabc21191193e87b35dec'),
                 (new,'2e2530b90f9f402d21f0021d3f31d93242cff070b085ce2eea6382ae93af7989')]:
    assert sha(p)==digest,str(p)
assert read(Q/'sealed.json')['prediction']==sha(new)
assert read(N/'full.sealed.json')['prediction']==sha(old)
assert not (O/'plan.json').exists()
pop=read_jsonl(lock)
assert len(pop)==60 and len({x["id"] for x in pop})==60
for x in pop:
    assert set(x)=={'id','image'} and sha(D/x['image'])==Path(x['image']).stem
config=JudgeConfig(**read(cfg))
assert config.backend=='local'
historical=read(N/'judge-full/scores.jsonl.protocol.json')
assert historical['rubric']==RUBRIC
f=prepare_candidates(lock,[new],O/'final/blind',seed=42)
h=prepare_candidates(lock,[old],O/'previous/blind',seed=42)
assert h==read_jsonl(N/'judge-full/blind/candidates.jsonl')
assert len(h)==len(f)==60 and all(a['image']==b['image'] and a['image_id']==b['image_id'] and a['sample_id']==b['sample_id'] and a['status']==b['status']=='ready' for a,b in zip(h,f))
diff=[a for a,b in zip(h,f) if a['caption']!=b['caption']]
assert len(diff)==14
other=O/'previous/changed-inputs.jsonl'
write_jsonl(other,diff)
meta={'count':60,'old_changed':len(diff),'common':60-len(diff),'seed':42,'policy':'Judge all 60 final captions first. Then independently judge old captions for changed images only. Use one shared judgement for identical RGB-caption pairs for the matched comparison. No reference captions or scores in inputs.',
 'time':datetime.now(timezone.utc).isoformat(),'files':{str(p):sha(p) for p in [cfg,lock,new,old,Path(__file__),Path('foodlens/judge.py'),Path('foodlens/qwen.py'),O/'final/blind/candidates.jsonl',other]},'git':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv'],text=True).strip(),'dimensions':list(DIMENSIONS)}
write_json(O/'plan.json',meta)
stamp('validated',meta['gpu'])
backend=LocalJudge(config)
assert backend.version['config']==historical['backend']['config']
stamp('model ready; matching historical config',backend.version==historical['backend'])
for tag,file,dest in [('final',O/'final/blind/candidates.jsonl',O/'final/scores.jsonl'),('old_different',other,O/'previous/changed-scores.jsonl')]:
    assert not dest.exists()
    start=time.monotonic()
    summary=run_judge(config,file,D,dest,backend=backend)
    stamp(tag,summary['samples'],summary['successful'],time.monotonic()-start)
    write_json(O/(tag+'-seal.json'),dict(plan=sha(O/'plan.json'),source=sha(file),scores=sha(dest),time=datetime.now(timezone.utc).isoformat()))
stamp('finished')
