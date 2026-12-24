"""Paired 4-reward model B screen. Train-only scales; held-out metrics kept separate."""
import os
os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD']='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,json,time,copy,hashlib,shutil,fcntl,traceback
from pathlib import Path
from functools import partial
from itertools import islice
from dataclasses import asdict
ROOT=Path(__file__).resolve().parent
if not (ROOT/"source"/"foodlens").is_dir(): raise RuntimeError("Run prepare.py and use the generated scripts in artifacts")
sys.path.insert(0,str(ROOT))
import baseline_runner as B
H=B.H;torch=B.torch;np=B.np
from torch.utils.data import DataLoader
from foodlens.scst import generate_policy,captions_from_tokens,policy_loss
from foodlens.runtime import write_json,write_jsonl,append_log,to_device,autocast,environment
from reward_metrics import Entities,Clip,Reward,build_entities,supplemental
OLD=ROOT.parent/'b-scst-screen-v1'
KINDS=['cider','entity','cider-entity','cider-clip']
START=time.monotonic()
def status(state,**kw):write_json(ROOT/'status.json',dict(state=state,updated_at=H.now(),seconds=time.monotonic()-START,**kw))
def loader(train,collator,cycle=0):
 return DataLoader(train,batch_size=16,shuffle=True,num_workers=0,collate_fn=collator,generator=torch.Generator().manual_seed(42+cycle))
def norm(loss,params):
 g=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
 return sum(float(x.detach().double().square().sum()) for x in g if x is not None)**.5
def pair(model,batch,vocab,update):
 model.train()
 with autocast(torch.device('cuda'),'bf16'):
  ce=H.token_loss(model(batch['images'],batch['inputs']),batch['targets'])
  model.eval()
  with torch.random.fork_rng(devices=[0]):
   torch.manual_seed(900000+update)
   with torch.no_grad():greedy,_=generate_policy(model,batch['images'],max_tokens=64,sample=False)
   sampled,logp=generate_policy(model,batch['images'],max_tokens=64,sample=True)
 model.train()
 return ce,sampled,logp,captions_from_tokens(sampled,vocab),captions_from_tokens(greedy,vocab)

def calibrate(config,train,collator,entities,clip,cider,references):
 status('running',stage='train-only-reward-calibration')
 model,vocab,cp=H.restore_model(H.BASE,'cuda');H.seed_everything(42)
 reward=Reward('cider-clip',entities,clip,cider,references)
 advantages={k:[] for k in ['cider','entity','clip']};records=[]
 for u,cpu in enumerate(islice(loader(train,collator),8),1):
  batch=to_device(cpu,torch.device('cuda'));reward.set_batch(batch['ids'],batch['images'],True)
  with torch.no_grad():ce,tokens,logp,s,g=pair(model,batch,vocab,u)
  a=reward.components(batch['ids'],s,True);b=reward.components(batch['ids'],g,True)
  for k in advantages:advantages[k].extend((a[k]-b[k]).tolist())
  records.append({'batch_ids':batch['ids'],'sample':s,'greedy':g,'sample_rewards':{k:v.tolist() for k,v in a.items()},'greedy_rewards':{k:v.tolist() for k,v in b.items()}})
 std={k:max(float(np.std(v)),1e-4) for k,v in advantages.items()}
 if any(float(np.std(v))<1e-4 for v in advantages.values()):raise RuntimeError('Degenerate calibration reward; inspect entity coverage or image/text scoring')
 del model,cp;torch.cuda.empty_cache()
 model,vocab,cp=H.restore_model(H.BASE,'cuda');H.seed_everything(42)
 ratios={k:[] for k in KINDS};raw=[]
 for u,cpu in enumerate(islice(loader(train,collator),8),1):
  batch=to_device(cpu,torch.device('cuda'));ce,tokens,logp,s,g=pair(model,batch,vocab,u)
  assert s==records[u-1]['sample'] and g==records[u-1]['greedy']
  params=[p for p in model.parameters() if p.requires_grad];cn=norm(ce,params);row={'update':u,'ce_gradient_norm':cn}
  a={k:np.array(v) for k,v in records[u-1]['sample_rewards'].items()};b={k:np.array(v) for k,v in records[u-1]['greedy_rewards'].items()}
  for kind in KINDS:
   r=Reward(kind,entities,clip,cider,references,std)
   loss=policy_loss(logp,tokens,logp.new_tensor(r.combine(a)),logp.new_tensor(r.combine(b)))
   rn=norm(loss,params)
   if rn<1e-8:raise RuntimeError('Zero RL calibration gradient: '+kind)
   ratios[kind].append(cn/rn);row[kind]={'rl_gradient_norm':rn,'ce_to_rl_ratio':cn/rn}
  raw.append(row)
  del ce,logp,loss
 scales={k:float(np.median(v)) for k,v in ratios.items()}
 result={'fit_split':'train','batches':8,'samples':128,'seed':42,'advantage_std':std,'rl_scales':scales,
  'target':'median initial weighted RL/CE gradient ratio approximately 1 at eta=.5; fixed scales thereafter',
  'calibration_batch_diagnostics':raw,'records':records}
 write_json(ROOT/'calibration.json',result)
 del model,cp;torch.cuda.empty_cache();return result

def evaluate_existing(entities,clip,valrows,valfeatures):
 status('running',stage='supplement-existing-A-B-outputs')
 result=[]
 for source,label in [(ROOT.parent/'scst-eta-screen-v2','A'),(OLD,'B')]:
  paths=[source/'baseline_predictions.jsonl']+sorted(source.glob('eta-*/predictions-*.jsonl'))
  for p in paths:
   if not p.exists():continue
   preds={x['id']:x for x in map(json.loads,p.read_text().splitlines())}
   assert set(preds)=={r['id'] for r in valrows}
   values=supplemental(entities,clip,valrows,preds,valfeatures)
   dest=ROOT/'existing-evaluations'/label/p.relative_to(source).with_suffix('.json')
   write_json(dest,values)
   result.append({'model':label,'predictions':str(p.relative_to(source)),**values['summary']})
   write_json(ROOT/'existing-summary.json',result)
 print('EXISTING_EVALUATIONS_COMPLETE',len(result),flush=True)

def main():
 lock=open(ROOT.parent/'.scst-reward-screen.lock','a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 torch.set_num_threads(2);device,_=H.runtime('cuda','bf16',True)
 assert not (ROOT/'plan.json').exists(),'Use a new output directory for a fresh run'
 assert H.sha(H.BASE)=='e53b47c33c8ad385cc8f6caf89f363a52ea62a1cdddd4e54a4fb0fe6060593b9'
 assert H.sha(H.MANIFEST)=='9d85e824a84a87e3c790dec34e8df8064586d1d368b3dc6d8a0ffc7d8d417485'
 source_hashes=json.loads((OLD/'source-hashes.json').read_text())
 assert all(H.sha(ROOT/'source'/n)==v for n,v in source_hashes.items())
 config=H.TrainConfig(**dict(json.loads((ROOT/'scst.json').read_text()),family='B'))
 config.lr=1e-5;config.epochs=3;config.scheduler_gamma=1.;config.scheduler_step=100000
 train=H.CaptionManifestDataset(H.MANIFEST,H.DATA,split='train');val=H.CaptionManifestDataset(H.MANIFEST,H.DATA,split='val')
 subset=copy.copy(val);subset.rows=[json.loads(x) for x in (OLD/'validation_subset.jsonl').read_text().splitlines()]
 assert len(subset)==512 and len(train)==17758 and len(val)==1993
 entities=Entities(ROOT/'entities.json')
 clip=Clip(os.environ["FOODLENS_CLIP"])
 status('running',stage='cache-validation-CLIP-features')
 features=clip.paths(subset.rows,H.DATA)
 torch.save({'ids':[r['id'] for r in subset.rows],'features':features.cpu()},ROOT/'validation-clip-features.pt')
 references={r['id']:r['caption'] for r in train.rows}
 cider=B.CiderDReward(H.PRIOR/'train_df.json',{i:[c] for i,c in references.items()},manifest_sha256=H.sha(H.MANIFEST))
 model,vocab,cp=H.restore_model(H.BASE,'cuda');del model,cp;torch.cuda.empty_cache()
 collator=partial(H.collate_caption,vocab=vocab,max_tokens=64)
 plan={'arms':KINDS,'updates_each':300,'batch_size':16,'lr':1e-5,'eta':.5,'seed':42,'precision':'bf16',
 'optimizer':'original B AdamW state retained; constant LR','source_hashes':source_hashes,
 'baseline_sha256':H.sha(H.BASE),'manifest_sha256':H.sha(H.MANIFEST),'train_df_sha256':H.sha(H.PRIOR/'train_df.json'),
 'subset_sha256':H.sha(OLD/'validation_subset.jsonl'),'entity_rules_sha256':H.sha(ROOT/'entities.json'),
 'clip':dict(json.loads((ROOT/'clip-revision.json').read_text()),formula='2.5*max(0,cosine)',prefix='A photo depicts ',max_text_tokens=77,precision='fp32',
  evaluation_image='standard CLIP image processor on original RGB',training_image='caption input crop and flip; ImageNet normalization inverted and CLIP normalization applied',
  reference_free=True,weights_sha256=H.sha(Path(os.environ["FOODLENS_CLIP"])/"pytorch_model.bin")),
 'validation_updates':[0,100,200,300],'early_stopping':'disabled during paired 300-step screen',
 'selection':{'primary':'Pareto screen entity_macro_F1 and CLIPScore; baseline included','cider_guardrail_relative_drop':.02,'no_forced_winner':True,
  'next_stage':'at most 2 candidates, full validation confirmation and image-based blind review before final selection'},
 'metrics':['BLEU-4','METEOR','ROUGE-L','CIDEr-D','entity_macro_F1','entity_micro_F1','entity_precision','entity_recall','CLIPScore'],
 'environment':environment(),'test_access':False,'runner_hashes':{p.name:H.sha(p) for p in ROOT.glob('*.py')},
 'limitations':['rule-based entity proxy, incomplete reference ingredients','one training seed','subset is reused development set','CLIPScore used as both reward and one evaluation; independent human review still required','calibrated CIDEr differs from historical eta=.5 run']}
 write_json(ROOT/'plan.json',plan)
 evaluate_existing(entities,clip,subset.rows,features)
 calibration=calibrate(config,train,collator,entities,clip,cider,references)
 baseline_pred={x['id']:x for x in map(json.loads,(OLD/'baseline_predictions.jsonl').read_text().splitlines())}
 baseline=supplemental(entities,clip,subset.rows,baseline_pred,features)
 write_json(ROOT/'baseline-supplemental.json',baseline)
 original=json.loads((OLD/'baseline.json').read_text())['validation']
 results=[];orders=[];augs=[]
 for kind in KINDS:
  out=ROOT/kind;out.mkdir();status('running',stage='initialize-arm',arm=kind,update=0)
  model,vocab,cp=H.restore_model(H.BASE,'cuda');opt=H.create_optimizer(model,config,cp,True,1e-5)
  assert len(opt.state)==65 and all(float(s['step'])==23310 for s in opt.state.values())
  reward=Reward(kind,entities,clip,cider,references,calibration['advantage_std'],calibration['rl_scales'][kind])
  H.seed_everything(42);seq=hashlib.sha256();aug={};es=[];updates=0;arm_start=time.monotonic()
  for cycle in range(3):
   for cpu in islice(loader(train,collator,cycle),100):
    updates+=1;status('running',stage='train',arm=kind,update=updates)
    seq.update(json.dumps(cpu['ids']).encode())
    if updates in {1,2,3,100,200,300}:aug[str(updates)]=hashlib.sha256(cpu['images'].numpy().tobytes()).hexdigest()
    batch=to_device(cpu,device);reward.set_batch(batch['ids'],batch['images'])
    t=time.monotonic();info,rows=B.step(model,opt,batch,.5,reward,vocab,updates,diagnose=updates in {1,100,300})
    info['seconds']=time.monotonic()-t;info['raw_reward_calls']=reward.calls
    append_log(out/'train.jsonl',info)
    append_log(out/'rewards.jsonl',{'update':updates,'rewards':rows})
   status('running',stage='subset-validation',arm=kind,update=updates)
   vr,vp,vs,vt=H.evaluate(model,subset,config,vocab,collator)
   state=H.random_state()
   sup=supplemental(entities,clip,subset.rows,vp,features)
   H.restore_random_state(state)
   write_json(out/f'metrics-{updates}.json',vr);write_json(out/f'supplemental-{updates}.json',sup)
   write_jsonl(out/f'predictions-{updates}.jsonl',({'id':i,**p} for i,p in vp.items()))
   row={'update':updates,'validation':vs,'supplemental':sup['summary'],'evaluation_seconds':vt}
   es.append(row);append_log(out/'evaluations.jsonl',row)
   metadata={'model_family':'B','train_config':dict(asdict(config),scst_weight=.5,method='scst'),
    'checkpoint_role':'screening','reward_kind':kind,'reward_scale':reward.scale,'normalizers':reward.normalizers,
    'input_hashes':{'manifest':H.sha(H.MANIFEST),'initial_checkpoint':H.sha(H.BASE)},'entity_rules_sha256':H.sha(ROOT/'entities.json')}
   H.save_checkpoint(out/f'checkpoint-{updates}.pt',model,opt,None,vocab=vocab,statistics=None,metadata=metadata,step=updates,
    progress={'epoch':cycle+1,'step':updates,'best':max(original['scores']['CIDEr-D'],*[e['validation']['scores']['CIDEr-D'] for e in es]),'bad_epochs':0})
   print(json.dumps({'arm':kind,'update':updates,'cider':vs['scores']['CIDEr-D'],**sup['summary']}),flush=True)
  result={'arm':kind,'updates':updates,'evaluations':es,'order_sha256':seq.hexdigest(),'augmentation_checks':aug,'seconds':time.monotonic()-arm_start}
  results.append(result);orders.append(seq.hexdigest());augs.append(aug);write_json(ROOT/'partial-results.json',results)
  del model,opt,cp;torch.cuda.empty_cache()
 assert len(set(orders))==1 and all(x==augs[0] for x in augs)
 assert orders[0]==json.loads((OLD/'comparison-300.json').read_text())['arms'][0]['order_sha256']
 final={'baseline':original,'baseline_supplemental':baseline['summary'],'arms':results,'paired_order_verified':True,'sampled_augmentation_equal':True,
  'historical_ce_300_order_verified':True,'seconds':time.monotonic()-START,'full_validation_evaluated':False,'test_evaluated':False}
 write_json(ROOT/'comparison.json',final)
 status('completed',stage='complete',arms_completed=4)
if __name__=='__main__':
 try:
  with torch.serialization.safe_globals([np.ndarray,np.dtype,np.dtypes.UInt32DType,np._core.multiarray._reconstruct]):main()
 except BaseException as e:
  status('failed',error_type=type(e).__name__,error=str(e));traceback.print_exc();raise
