"""Frozen six-cell Test preparation/execution; prepare never loads a model or runs inference.

CLI: python -m scripts.stage5_test prepare --out NEW_DIR
     python -m scripts.stage5_test execute --prepared DIR --out RUN_DIR [--resume]
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,ast,csv,hashlib,json,os,signal,subprocess,sys,time,shutil,fcntl
import numpy as np
from foodlens.data import read_jsonl
from foodlens.extensions import get_nutrition_prompt
from foodlens.runtime import write_json
from scripts.prompt_paired_bootstrap import contributions,aggregate,metric_vector,validate_against_literal_evaluation

ROOT=Path(__file__).resolve().parents[1]
STAGE4=ROOT/'artifacts/prompt-lora-stage4/run-20261201T173528Z'
OLD=ROOT/'artifacts/required-20261125-accelerated'
REPORTS=Path(os.environ.get('FOODLENS_REPORTS', ROOT.parents[1]/'reports'))
EVIDENCE=(REPORTS/'final_qwen_diagnosis_2026-11-29/evidence')
TEXT_METRICS=['BLEU-4','METEOR','ROUGE-L','CIDEr-D']
KEYS=['name_micro_f1','name_macro_f1',*[k+'_mae' for k in ['total_weight_g','total_calories_kcal','protein_g','fat_g','carbohydrate_g']],'name_micro_precision','name_micro_recall']
COEFFICIENTS={'D-B':[0,-1,0,1,0,0],'F-D':[0,0,0,-1,0,1],'F-C':[0,0,-1,0,0,1],'B-A':[-1,1,0,0,0,0],'D-C':[0,0,-1,1,0,0],'E-C':[0,0,-1,0,1,0],'F-E':[0,0,0,0,-1,1],'C-A':[-1,0,1,0,0,0],'(D-C)-(B-A)':[1,-1,-1,1,0,0],'(F-E)-(D-C)':[0,0,1,-1,-1,1]}

def sha256(path):
    """Bounded-memory integrity audit, also safe on AutoDL's 2GiB CPU tier."""
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def save(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def save_once_equal(path,value):
    path=Path(path)
    if path.exists():
        if json.loads(path.read_text())!=value:raise ValueError('immutable output differs: '+str(path))
    else:save(path,value)

def manifest(path,rows):
 with Path(path).open('x') as f:
  for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
def unique_rows(path,ids):
 rows=read_jsonl(path);actual=[r['id'] for r in rows]
 if len(actual)!=len(set(actual)) or set(actual)!=set(ids):raise ValueError(f'prediction ID mismatch: {path}')
 if any('raw' not in r or 'status' not in r for r in rows):raise ValueError('missing raw/failure status')
 return rows

def split_rows(rows,parts=3):
 n,r=divmod(len(rows),parts);out=[];pos=0
 for i in range(parts):length=n+(i<r);out.append(rows[pos:pos+length]);pos+=length
 return out

def matrix(l0,l1):
 return {label:{'model':model,'training_prompt':train,'prompt_id':prompt,'adapter':str(adapter) if adapter else None} for label,model,train,prompt,adapter in [('A','M0',None,'P0',None),('B','M0',None,'P2-Completion',None),('C','L0','P0','P0',l0),('D','L0','P0','P2-Completion',l0),('E','L1','P2-Completion','P0',l1),('F','L1','P2-Completion','P2-Completion',l1)]}

def diagnostic_exclusions(roots,test_ids):
 sources={};files={};missing=[]
 for root in roots:
  for path in sorted(Path(root).rglob('predictions.jsonl')):
   if 'source_snapshot' in path.parts:continue
   rows=read_jsonl(path)
   if not rows:missing.append(str(path)+': empty');continue
   files[str(path)]=sha256(path)
   for i,row in enumerate(rows):
    for field in ['id','image_source_id','image_path']:
     value=row.get(field);sid=Path(value).stem if field=='image_path' and isinstance(value,str) else value
     if sid in test_ids:sources.setdefault(sid,[]).append({'file':str(path),'line':i+1,'field':field,'sha256':files[str(path)]})
 # Report missing expected arms; do not pretend plans are proof of actual execution.
 for arm in ['E1','E2','E3','E3b','E4']:
  if not any(any(r.get('arm')==arm for r in read_jsonl(p)) for p in files):missing.append('No actual prediction records for '+arm)
 return {'excluded_ids':sorted(sources),'sources_by_id':sources,'evidence_files':files,'incomplete_records':missing,'scope_limit':'All recoverable E1/E2/E3/E3b/E4 actual prediction records in the three specified historical report roots; unrecorded human inspection cannot be reconstructed. Full-corpus baseline scoring is not sample-level Prompt development.'}

def ast_function(source,name):
 tree=ast.parse(source);node=next(n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name);return ast.dump(node,include_attributes=False)

def legacy_reuse(label,path,ids,reference,proof):
 """A missing modern field alone is not rejection; require an auditable legacy proof chain."""
 checks={};reason=[]
 try:
  rows=unique_rows(path,ids);pp=json.loads(Path(str(path)+'.protocol.json').read_text())
  checks['qwen_config']=pp['qwen_config']==reference['qwen_config'];checks['processor']=pp['processor_signature']==reference['processor_signature'];checks['adapter']=pp['adapter']==(label=='C')
  checks['manifest']=pp['manifest_sha256']==proof['manifest_sha256'];checks['source_snapshot']=pp['environment']['python_source_sha256']==proof['source_digest'];checks['P0_and_generation_source']=proof['source_protocol_verified']
  checks['successful_original_command']=proof['successful_command'];checks['prediction_output_hash']=proof['outputs'].get(str(Path(path).resolve()))==sha256(path)
  checks['L0_binding']=True if label=='A' else proof['adapter_binding_verified']
  checks['revision_weight_identity']=proof['weights_verified']
  checks['raw_tokens_or_explicit_failure']=all(('raw_token_ids' in r and 'eos' in r and 'truncated' in r) or r['status']=='inference_failed' for r in rows)
  reason=[k for k,v in checks.items() if not v]
 except (OSError,ValueError,KeyError,TypeError) as error:reason.append(str(error))
 return {'reusable':not reason,'checks':checks,'reasons':reason,'path':str(path),'protocol':str(path)+'.protocol.json','legacy_metadata_inferred_from_verified_source_and_command':True}

def prepare(out):
 out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
 old_manifest=OLD/'manifests/nutrition_test_rgb.jsonl';annotation=ROOT/'../data/annotations/test.jsonl';truth=read_jsonl(annotation);rows=read_jsonl(old_manifest);ids=[r['id'] for r in rows]
 if len(ids)!=506 or len(set(ids))!=506 or rows!=[{'id':r['dish_id'],'image':r['image']} for r in truth]:raise ValueError('original Test manifest mismatch')
 if any(set(r)!={'id','image'} for r in rows):raise ValueError('RGB-only manifest required')
 manifest(out/'test506.jsonl',rows)
 roots=[EVIDENCE.parents[0],(REPORTS/'gpu_validation_2026-11-29'),(REPORTS/'server_diagnosis_2026-11-29')]
 excluded=diagnostic_exclusions(roots,set(ids));save(out/'excluded_diagnostic_ids.json',excluded);excluded_set=set(excluded['excluded_ids']);supplement=[r for r in rows if r['id'] not in excluded_set];manifest(out/'test_supplement.jsonl',supplement)
 for i,part in enumerate(split_rows(rows)):manifest(out/f'shard{i+1}.jsonl',part)
 ref=json.loads((STAGE4/'matrix414/D/predictions.jsonl.protocol.json').read_text());l0=(OLD/'qwen-lora/trainer/checkpoint-441').resolve();l1=(STAGE4/'l1/trainer/checkpoint-441').resolve();cells=matrix(l0,l1)
 save(out/'qwen.json',ref['qwen_config']);save(out/'prompts.json',{k:get_nutrition_prompt(k) for k in ['P0','P2-Completion']})
 source=EVIDENCE/'source_snapshot/foodlens';h=hashlib.sha256()
 for f in sorted(source.rglob('*.py')):h.update(f.relative_to(source).as_posix().encode());h.update(f.read_bytes())
 historical_qwen=(source/'qwen.py').read_text();oldext=ast.parse((source/'extensions.py').read_text());p0=next(ast.literal_eval(n.value) for n in oldext.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FIXED_NUTRITION_INSTRUCTION' for t in n.targets))
 code_verified=p0==get_nutrition_prompt('P0') and ast_function(historical_qwen,'generate_qwen')==ast_function((ROOT/'foodlens/qwen.py').read_text(),'generate_qwen')
 # Snapshot is cryptographically bound to original runtime environment, not guessed from git HEAD.
 runner_path=OLD/'.runner/qwen-pair/status.json';state=json.loads(runner_path.read_text());stage=state['stages']['test-pair'];attempt=stage['attempts'][-1];command=attempt['command'];arg=lambda k:command[command.index(k)+1]
 pointer=Path(arg('--adapter'));point=json.loads(pointer.read_text());adapter=(pointer.parent/point['checkpoint']).resolve();hashes=attempt['input_hashes']
 bind=adapter==l0 and hashes.get(str(pointer))==sha256(pointer) and all(hashes.get(str(l0/name))==sha256(l0/name) for name in ['adapter_model.safetensors','adapter_config.json'])
 identity=json.loads((STAGE4/'preflight.json').read_text())['model_files'];stage4_inventory=json.loads((STAGE4/'artifact_sha256.json').read_text());identity.update({str(l1/f):stage4_inventory[str((l1/f).relative_to(STAGE4))] for f in ['adapter_model.safetensors','adapter_config.json','protocol.json','run.json']})
 for path,expected in identity.items():
  if sha256(path)!=expected:raise ValueError('Frozen weight/Processor file changed: '+path)
 proof={'manifest_sha256':sha256(old_manifest),'source_digest':h.hexdigest(),'source_protocol_verified':code_verified,'successful_command':stage['status']=='completed' and attempt['exit_code']==0 and arg('--manifest')==str(old_manifest) and json.loads(Path(arg('--qwen-config')).read_text())==ref['qwen_config'],'outputs':stage['outputs'],'adapter_binding_verified':bind,'weights_verified':True,'command_record':str(runner_path),'actual_command':command}
 reuse={k:legacy_reuse(k,OLD/'qwen-pair'/name,ids,ref,proof) for k,name in [('A','original.jsonl'),('C','finetuned.jsonl')]};save(out/'reuse_audit.json',{'groups':reuse,'proof':proof})
 images={str((ROOT/'../data'/r['image']).resolve()):sha256(ROOT/'../data'/r['image']) for r in rows}
 frozen={**identity,**images,str(annotation.resolve()):sha256(annotation),str(runner_path):sha256(runner_path),str(pointer):sha256(pointer)}
 for f in source.rglob('*.py'):frozen[str(f)]=sha256(f)
 for r in reuse.values():
  if r['reusable']:
   for path in [r['path'],r['protocol']]:frozen[path]=sha256(path)
 frozen.update(excluded['evidence_files'])
 for folder in [ROOT/'foodlens',ROOT/'scripts']:
  for f in folder.rglob('*.py'):frozen[str(f)]=sha256(f)
 save(out/'plan.json',{'format':'foodlens.stage5.v1','cells':cells,'reference_protocol':{k:ref[k] for k in ['qwen_config','processor_signature','generation_config','model_id','model_revision','processor_revision']},'reuse':reuse,'full_count':506,'supplement_count':len(supplement),'pending_groups':[k for k in cells if not reuse.get(k,{}).get('reusable')],'annotation':str(annotation.resolve()),'data_root':str((ROOT/'../data').resolve()),'frozen_files':frozen,'prepared_file_hashes':{f.name:sha256(f) for f in out.iterdir() if f.is_file()},'runtime_versions':{k:v for k,v in ref['environment'].items() if k in ['python','torch','torchvision','transformers','peft','accelerate','numpy','pillow']},'no_inference_during_preparation':True,'shutdown_enabled':False})
 return json.loads((out/'plan.json').read_text())

def validate_protocol(pp,cell,reference,manifest_path):
 for key,value in reference.items():
  if pp.get(key)!=value:raise ValueError('protocol mismatch: '+key)
 if pp.get('prompt_id')!=cell['prompt_id'] or pp.get('prompt_text')!=get_nutrition_prompt(cell['prompt_id']):raise ValueError('Prompt mismatch')
 if pp.get('dataset_split')!='test' or pp.get('adapter')!=bool(cell['adapter']):raise ValueError('split/adapter mismatch')
 actual=pp.get('adapter_path');expected=cell['adapter']
 if actual!=expected:raise ValueError('adapter path mismatch')
 if pp.get('manifest_sha256')!=sha256(manifest_path):raise ValueError('manifest hash mismatch')

def validate_done(folder,spec,reference):
 folder=Path(folder);marker=folder/'done.json'
 if not marker.exists():return False
 done=json.loads(marker.read_text())
 if done['spec_hash']!=digest(spec):raise ValueError('completed shard spec changed')
 for name in ['predictions.jsonl','predictions.jsonl.protocol.json']:
  if sha256(folder/name)!=done['hashes'][name]:raise ValueError('completed shard corrupted')
 unique_rows(folder/'predictions.jsonl',[r['id'] for r in read_jsonl(spec['manifest'])]);validate_protocol(json.loads((folder/'predictions.jsonl.protocol.json').read_text()),spec['cell'],reference,spec['manifest']);return True

def worker_command(spec,config,data_root,out):
 cli=[sys.executable,'-m','scripts.stage5_observe',str(out),'qwen-predict','--qwen-config',str(config),'--manifest',spec['manifest'],'--data-root',str(data_root),'--split','test','--prompt-id',spec['cell']['prompt_id'],'--out',str(Path(out)/'predictions.jsonl')]
 if spec['cell']['adapter']:cli+=['--adapter',spec['cell']['adapter']]
 return cli

def merge_sources(destination,ids,paths,protocol):
 raw={};sources=[]
 for path in map(Path,paths):
  for line in path.read_bytes().splitlines(keepends=True):
   sid=json.loads(line)['id']
   if sid in raw:raise ValueError('duplicate merge ID')
   raw[sid]=line if line.endswith(b'\n') else line+b'\n'
  sources.append({'path':str(path),'sha256':sha256(path),'protocol_sha256':sha256(str(path)+'.protocol.json')})
 if set(raw)!=set(ids):raise ValueError('missing/extra merge ID')
 destination=Path(destination);destination.mkdir()
 with (destination/'predictions.jsonl').open('xb') as f:
  for sid in ids:f.write(raw[sid])
 save(destination/'predictions.jsonl.protocol.json',{**protocol,'assembly':{'source_rows_preserved':True,'sources':sources,'count':len(ids)}})
 save(destination/'complete.json',{'hashes':{n:sha256(destination/n) for n in ['predictions.jsonl','predictions.jsonl.protocol.json']}})

def bootstrap(truth,preds,ids,replicates=10000,seed=42):
 n=len(ids)
 if not n:raise ValueError('empty evaluation population')
 indices=np.random.default_rng(seed).integers(0,n,size=(replicates,n),dtype=np.int32);reps=[];points=[]
 for cell in 'ABCDEF':
  stats=contributions(truth,preds[cell],ids);validate_against_literal_evaluation(truth,preds[cell],ids,stats);point=aggregate(stats.sum(axis=0),n);np.testing.assert_allclose(point,metric_vector(__import__('foodlens.metrics',fromlist=['evaluate_records']).evaluate_records({i:truth[i] for i in ids},{i:preds[cell][i] for i in ids})),atol=1e-12)
  rr=np.empty((replicates,9))
  for start in range(0,replicates,250):rr[start:start+250]=aggregate(stats[indices[start:start+250]].sum(axis=1),n)
  points.append(point);reps.append(rr)
 reps=np.array(reps);points=np.array(points);rows=[]
 for name,c in COEFFICIENTS.items():
  delta=np.einsum('c,crk->rk',c,reps);point=np.einsum('c,ck->k',c,points);bounds=np.quantile(delta,[.025,.975],axis=0,method='linear')
  for j,k in enumerate(KEYS):rows.append({'contrast':name,'metric':k,'estimate':float(point[j]),'ci95_low':float(bounds[0,j]),'ci95_high':float(bounds[1,j])})
 return rows,{'indices':indices,'replicates':reps,'points':points,'ids':np.array(ids),'metric_keys':np.array(KEYS)}

def checked_plan(prepared):
 prepared=Path(prepared);plan=json.loads((prepared/'plan.json').read_text())
 for name,value in plan['prepared_file_hashes'].items():
  if sha256(prepared/name)!=value:raise ValueError('prepared input changed: '+name)
 for path,value in plan['frozen_files'].items():
  if sha256(path)!=value:raise ValueError('frozen input/code changed: '+path)
 if json.loads((prepared/'prompts.json').read_text())!={k:get_nutrition_prompt(k) for k in ['P0','P2-Completion']}:raise ValueError('Prompt registry changed')
 return plan

def discover_done(out,spec,reference):
 parent=Path(out)/'jobs'/spec['id'];valid=[]
 for folder in sorted(parent.glob('attempt-*')):
  if validate_done(folder,spec,reference):valid.append(folder)
  elif (folder/'process.json').exists():
   import psutil
   pid=json.loads((folder/'process.json').read_text())['pid']
   try:
    p=psutil.Process(pid)
    if p.is_running() and p.status()!=psutil.STATUS_ZOMBIE and str(folder) in p.cmdline():raise RuntimeError('Previous shard process still alive: '+str(pid))
   except psutil.NoSuchProcess:pass
 return valid[-1] if valid else None

def schedule(specs,out,prepared,plan,limit=3,spawn=None,sample=None):
 """Stage4's global queue (no per-group barriers); durable completion markers enable resume."""
 import psutil
 spawn=spawn or subprocess.Popen;out=Path(out);active=[];done={};queue=[];limit=min(3,limit);attempt_tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
 for spec in specs:
  previous=discover_done(out,spec,plan['reference_protocol'])
  if previous:done[spec['id']]=previous
  else:queue.append(spec)
 env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONUNBUFFERED':'1','PYTHONPATH':str(ROOT)}
 def stop():
  for j in active:
   if j['proc'].poll() is None:
    try:os.killpg(j['proc'].pid,signal.SIGTERM);j['proc'].wait(timeout=15)
    except subprocess.TimeoutExpired:os.killpg(j['proc'].pid,signal.SIGKILL);j['proc'].wait()
    except ProcessLookupError:pass
   j['log'].close()
 def interrupted(signum,frame):raise KeyboardInterrupt('Safe interruption requested')
 old_handlers={s:signal.signal(s,interrupted) for s in [signal.SIGINT,signal.SIGTERM]}
 try:
  with (out/'gpu.jsonl').open('a') as telemetry:
   while queue or active:
    while queue and len(active)<limit:
     spec=queue.pop(0);parent=out/'jobs'/spec['id'];parent.mkdir(parents=True,exist_ok=True);folder=parent/f'attempt-{len(list(parent.iterdir()))+1:03d}-{attempt_tag}';folder.mkdir()
     command=worker_command(spec,Path(prepared)/'qwen.json',plan['data_root'],folder);save(folder/'command.json',{'argv':command,'cwd':str(ROOT),'environment_overrides':{k:env[k] for k in ['HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','PYTHONUNBUFFERED','PYTHONPATH']}})
     with (out/'actual_commands.jsonl').open('a') as f:f.write(json.dumps({'argv':command,'cwd':str(ROOT),'folder':str(folder)})+'\n')
     log=(folder/'run.log').open('x')
     try:proc=spawn(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
     except BaseException:log.close();raise
     save(folder/'process.json',{'pid':proc.pid});active.append({'spec':spec,'folder':folder,'proc':proc,'log':log,'start':time.monotonic()})
     if sample is None:
      active[-1]['monitor']=psutil.Process(proc.pid);active[-1]['monitor'].cpu_percent()
    if sample:observation=sample()
    else:
     r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15)
     if r.returncode:raise RuntimeError('GPU monitoring failed: '+r.stderr)
     cpu=[]
     for j in active:
      try:p=j['monitor'];cpu.append({'pid':p.pid,'cpu_percent':p.cpu_percent(interval=None),'rss_bytes':p.memory_info().rss})
      except psutil.NoSuchProcess:pass
     observation={'gpu':r.stdout.strip(),'cpu':cpu}
    telemetry.write(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),**observation})+'\n');telemetry.flush()
    for job in list(active):
     code=job['proc'].poll()
     if code is None:continue
     job['log'].close();active.remove(job);folder=job['folder'];spec=job['spec'];save(folder/'timing.json',{'returncode':code,'seconds':time.monotonic()-job['start']})
     profile=(folder/'profile.jsonl').read_text() if (folder/'profile.jsonl').exists() else '';logtext=(folder/'run.log').read_text()
     if 'out of memory' in (profile+logtext).lower():
      # Bounded global downgrade; every failed/partial attempt is kept under its own directory.
      queue.insert(0,spec);queue.extend(j['spec'] for j in active);stop();active.clear();limit-=1
      save(folder/'oom.json',{'next_global_limit':limit,'partial_records_preserved':True})
      if limit<1:raise RuntimeError('OOM even with one worker; no protocol change permitted')
      break
     if code:raise RuntimeError('Worker failed: '+str(folder))
     unique_rows(folder/'predictions.jsonl',[r['id'] for r in read_jsonl(spec['manifest'])]);validate_protocol(json.loads((folder/'predictions.jsonl.protocol.json').read_text()),spec['cell'],plan['reference_protocol'],spec['manifest'])
     save(folder/'done.json',{'spec_hash':digest(spec),'hashes':{n:sha256(folder/n) for n in ['predictions.jsonl','predictions.jsonl.protocol.json']}});done[spec['id']]=folder
    if active:time.sleep(1)
 finally:
  stop()
  for s,h in old_handlers.items():signal.signal(s,h)
 return done

def evaluate_population(truth,predictions,ids,text_metrics=TEXT_METRICS):
 from foodlens.metrics import evaluate_records
 from foodlens.caption_metrics import score_record_texts
 selected={i:truth[i] for i in ids};results={}
 for cell in 'ABCDEF':
  pred={i:predictions[cell][i] for i in ids};structured=evaluate_records(selected,pred);results[cell]={'structured':structured,'text':score_record_texts(selected,pred,metrics=text_metrics)}
 return results

def csv_write(path,rows):
 with Path(path).open('x') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def evaluate_all(prepared,out,plan):
 from foodlens.schema import TOTAL_FIELDS
 from foodlens.caption_metrics import check_metric_dependencies
 check_metric_dependencies(TEXT_METRICS)
 truth={r['dish_id']:r['target'] for r in read_jsonl(plan['annotation'])};full=[r['id'] for r in read_jsonl(Path(prepared)/'test506.jsonl')];supplement=[r['id'] for r in read_jsonl(Path(prepared)/'test_supplement.jsonl')];pred={c:{r['id']:r for r in unique_rows(Path(out)/f'matrix/{c}/predictions.jsonl',full)} for c in 'ABCDEF'}
 input_hash=digest({'predictions':{c:sha256(Path(out)/f'matrix/{c}/predictions.jsonl') for c in 'ABCDEF'},'annotation':sha256(plan['annotation']),'full':full,'supplement':supplement,'text_metrics':TEXT_METRICS,'bootstrap_seed':42,'replicates':10000})
 final=Path(out)/'results'
 if final.exists():
  marker=json.loads((final/'complete.json').read_text())
  if marker.get('input_hash')!=input_hash:raise ValueError('evaluation input mismatch on resume')
  for p,h in marker['hashes'].items():
   if sha256(final/p)!=h:raise ValueError('evaluation output changed')
  return
 dest=Path(out)/('evaluation-attempt-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));dest.mkdir()
 for population,ids in [('full506',full),('supplement',supplement)]:
  metrics=evaluate_population(truth,pred,ids);save(dest/(population+'_metrics.json'),metrics);table=[]
  for cell,m in metrics.items():
   s=m['structured'];row={'group':cell,'population':population,'samples':len(ids),**{k:v for k,v in s.items() if isinstance(v,(int,float)) or v is None},**{k+'_'+error:s['totals'][k][error] for k in TOTAL_FIELDS for error in ['mae','mse']},**m['text']['scores']}
   row.update({group+'_'+k:s[group][k] for group in ['weight_matched','weight_union'] for k in ['mae','mse','count']})
   row['valid_empty']=round(s['empty_record_rate']*len(ids));row['valid_nonempty']=round((s['schema_valid_rate']-s['empty_record_rate'])*len(ids));row['invalid']=len(ids)-round(s['schema_valid_rate']*len(ids));table.append(row)
  csv_write(dest/('comparison506.csv' if population=='full506' else 'comparison_supplement.csv'),table)
  rows,archive=bootstrap(truth,pred,ids);csv_write(dest/(population+'_paired_bootstrap.csv'),rows);save(dest/(population+'_paired_bootstrap.json'),{'seed':42,'replicates':10000,'population':population,'samples':len(ids),'method':'shared image ID resampling, duplicates retained; Micro recomputed from TP/FP/FN; paired percentile 2.5/97.5 linear','results':rows});np.savez_compressed(dest/(population+'_paired_resamples.npz'),**archive)
 hashes={str(p.relative_to(dest)):sha256(p) for p in dest.iterdir() if p.is_file()};save(dest/'complete.json',{'hashes':hashes,'input_hash':input_hash});os.rename(dest,final)

def execute(prepared,out,resume=False):
 # This command is deliberately separate from prepare, and rejects no-GPU execution before any worker.
 import torch
 if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required; no CPU model inference fallback')
 prepared=Path(prepared).resolve();out=Path(out).resolve();plan=checked_plan(prepared)
 from importlib.metadata import version
 import platform
 for package,expected in plan['runtime_versions'].items():
  actual=platform.python_version() if package=='python' else version(package)
  if actual!=expected:raise ValueError('runtime version differs from Stage4: '+package)
 if out.exists() and (not resume or not (out/'run_binding.json').exists()):raise FileExistsError('refuse existing/unbound output; use a new directory or resume a bound Stage5 run')
 out.mkdir(parents=True,exist_ok=True)
 with (out/'execution.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  binding=out/'run_binding.json';binding_value={'prepared':str(prepared),'plan_sha256':sha256(prepared/'plan.json')}
  if binding.exists():
   if json.loads(binding.read_text())!=binding_value:raise ValueError('resume plan mismatch')
  else:save(binding,binding_value)
  # Only the known historical Java installation is used if Java is absent from PATH.
  from foodlens.caption_metrics import check_metric_dependencies
  check_metric_dependencies(TEXT_METRICS)
  write_json(out/'status.json',{'status':'running','prepared':str(prepared),'shutdown_enabled':False})
  try:
   specs=[{'id':f'{c}-shard{i+1}','cell':plan['cells'][c],'manifest':str(prepared/f'shard{i+1}.jsonl')} for c in plan['pending_groups'] for i in range(3)]
   done=schedule(specs,out,prepared,plan);ids=[r['id'] for r in read_jsonl(prepared/'test506.jsonl')];(out/'matrix').mkdir(exist_ok=True)
   for cell,route in plan['cells'].items():
    dest=out/'matrix'/cell
    if dest.exists():
     complete=json.loads((dest/'complete.json').read_text())
     for name,h in complete['hashes'].items():
      if sha256(dest/name)!=h:raise ValueError('assembled output changed')
     unique_rows(dest/'predictions.jsonl',ids);validate_protocol(json.loads((dest/'predictions.jsonl.protocol.json').read_text()),route,plan['reference_protocol'],prepared/'test506.jsonl');continue
    pp={**plan['reference_protocol'],'prompt_id':route['prompt_id'],'prompt_text':get_nutrition_prompt(route['prompt_id']),'adapter':bool(route['adapter']),'adapter_path':route['adapter'],'dataset_split':'test','manifest':str(prepared/'test506.jsonl'),'manifest_sha256':sha256(prepared/'test506.jsonl'),'training_prompt':route['training_prompt']}
    if plan['reuse'].get(cell,{}).get('reusable'):
     source=plan['reuse'][cell]['path'];paths=[source];pp['historical_protocol']=json.loads(Path(str(source)+'.protocol.json').read_text());pp['historical_reuse_audit']=plan['reuse'][cell]
    else:paths=[done[f'{cell}-shard{i+1}']/'predictions.jsonl' for i in range(3)]
    temporary=out/'matrix'/f'{cell}-assembly-{time.time_ns()}';merge_sources(temporary,ids,paths,pp);os.rename(temporary,dest)
   evaluate_all(prepared,out,plan);checked_plan(prepared)
   save_once_equal(out/'integrity.json',{'passed':True,'groups':6,'samples_per_group':506,'supplement_count':plan['supplement_count'],'frozen_inputs_unchanged':True,'failures_retained':True,'bootstrap_replicates':10000,'no_shutdown':True})
   commands=[json.loads(s) for s in (out/'actual_commands.jsonl').read_text().splitlines()] if (out/'actual_commands.jsonl').exists() else [];save_once_equal(out/'actual_commands.json',commands)
   import shlex
   command_text=''.join('cd '+shlex.quote(r['cwd'])+'\nPYTHONPATH='+shlex.quote(str(ROOT))+' '+shlex.join(r['argv'])+'\n' for r in commands)
   command_path=out/'actual_commands.sh'
   if command_path.exists():
    if command_path.read_text()!=command_text:raise ValueError('command snapshot differs; canonical append-only log retained')
   else:
    with command_path.open('x') as f:f.write(command_text)
   if not (out/'excluded_diagnostic_ids.json').exists():shutil.copy2(prepared/'excluded_diagnostic_ids.json',out/'excluded_diagnostic_ids.json')
   write_json(out/'status.json',{'status':'completed','samples':506,'supplement_count':plan['supplement_count'],'reused_groups':[c for c,r in plan['reuse'].items() if r['reusable']],'shutdown_enabled':False})
   write_json(out/'summary.json',{'status':'completed','matrix':'A/B/C/D/E/F','evaluation_scopes':['full506','supplement'],'results':str(out/'results'),'bootstrap_comparisons':list(COEFFICIENTS),'failures':'retained in all denominators; see per-population full metrics'})
  except BaseException as error:
   write_json(out/'status.json',{'status':'interrupted' if isinstance(error,KeyboardInterrupt) else 'failed','error':str(error),'resume':'same command with --resume; incomplete attempts kept, never silently reused','shutdown_enabled':False});raise

def main():
 parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True);p=sub.add_parser('prepare');p.add_argument('--out',required=True);p=sub.add_parser('execute');p.add_argument('--prepared',required=True);p.add_argument('--out',required=True);p.add_argument('--resume',action='store_true');args=parser.parse_args()
 if args.action=='prepare':
  plan=prepare(args.out);print(json.dumps({k:plan[k] for k in ['full_count','supplement_count','pending_groups','no_inference_during_preparation']},indent=2))
 else:execute(args.prepared,args.out,args.resume)
if __name__=='__main__':main()
