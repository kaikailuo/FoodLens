"""CPU-only Stage5 orchestration tests. No real models, datasets or GPU predictions."""
from pathlib import Path
import json,tempfile,unittest
from unittest.mock import patch
from scripts import stage5_test as s
from foodlens.schema import TOTAL_FIELDS

def target(value=10):return {'items':[{'name':'rice','weight_g':value}],**dict.fromkeys(TOTAL_FIELDS,value)}
def prediction(sid,value=10):return {'id':sid,'raw':json.dumps(target(value)),'status':'ok','raw_token_ids':[1,2],'eos':True,'truncated':False}
class Stage5Tests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.rows=[{'id':str(i),'image':f'{i}.png'} for i in range(7)];self.manifest=self.root/'manifest.jsonl';s.manifest(self.manifest,self.rows);self.cell=s.matrix('/l0','/l1')['F'];self.ref={'qwen_config':{'precision':'bf16'},'processor_signature':{'fixed':True},'generation_config':{'do_sample':False,'max_new_tokens':512},'model_id':'test','model_revision':'r','processor_revision':'r'};self.spec={'id':'F-shard1','cell':self.cell,'manifest':str(self.manifest)}
 def tearDown(self):self.temp.cleanup()
 def pp(self,spec=None):
  spec=spec or self.spec;return {**self.ref,'prompt_id':spec['cell']['prompt_id'],'prompt_text':s.get_nutrition_prompt(spec['cell']['prompt_id']),'adapter':bool(spec['cell']['adapter']),'adapter_path':spec['cell']['adapter'],'dataset_split':'test','manifest_sha256':s.sha256(spec['manifest'])}
 def files(self,folder,spec=None):
  folder.mkdir(parents=True,exist_ok=True);spec=spec or self.spec;s.manifest(folder/'predictions.jsonl',[prediction(r['id']) for r in s.read_jsonl(spec['manifest'])]);s.save(folder/'predictions.jsonl.protocol.json',self.pp(spec))
 def test_matrix_routing_defaults(self):
  cells=s.matrix('/l0','/l1');self.assertEqual(list(cells),list('ABCDEF'));self.assertIsNone(cells['A']['adapter']);self.assertEqual(cells['D']['adapter'],'/l0');self.assertEqual(cells['E']['adapter'],'/l1');self.assertEqual(cells['E']['training_prompt'],'P2-Completion');self.assertEqual([c['prompt_id'] for c in cells.values()],['P0','P2-Completion']*3)
  command=s.worker_command(self.spec,'config','data','out');self.assertEqual(command[command.index('--adapter')+1],'/l1');self.assertEqual(command[command.index('--split')+1],'test');self.assertEqual(command[command.index('--prompt-id')+1],'P2-Completion')
 def test_full506_shards(self):
  rows=[{'id':str(i)} for i in range(506)];parts=s.split_rows(rows);self.assertEqual(list(map(len,parts)),[169,169,168]);self.assertEqual(sum(parts,[]),rows)
 def test_exclusion_uses_actual_swapped_image(self):
  d=self.root/'E4';d.mkdir();s.manifest(d/'predictions.jsonl',[{'arm':'E4','id':'0','image_source_id':'1','image_path':'/images/2.png'}]);result=s.diagnostic_exclusions([self.root],{'0','1','2','3'});self.assertEqual(result['excluded_ids'],['0','1','2']);self.assertTrue(result['incomplete_records']);filtered=[r for r in self.rows if r['id'] not in result['excluded_ids']];self.assertEqual(len(filtered),4)
 def test_legacy_missing_new_fields_allowed_with_evidence(self):
  path=self.root/'old.jsonl';s.manifest(path,[prediction(r['id']) for r in self.rows]);pp={'qwen_config':self.ref['qwen_config'],'processor_signature':self.ref['processor_signature'],'manifest_sha256':'h','adapter':False,'environment':{'python_source_sha256':'source'}};s.save(str(path)+'.protocol.json',pp)
  proof={'manifest_sha256':'h','source_digest':'source','source_protocol_verified':True,'successful_command':True,'outputs':{str(path):s.sha256(path)},'adapter_binding_verified':True,'weights_verified':True}
  self.assertTrue(s.legacy_reuse('A',path,[r['id'] for r in self.rows],self.ref,proof)['reusable']);proof['source_protocol_verified']=False;self.assertFalse(s.legacy_reuse('A',path,[r['id'] for r in self.rows],self.ref,proof)['reusable'])
 def test_legacy_wrong_adapter_rejected(self):
  path=self.root/'old.jsonl';s.manifest(path,[prediction(r['id']) for r in self.rows]);s.save(str(path)+'.protocol.json',{'qwen_config':{},'processor_signature':{},'manifest_sha256':'','adapter':False,'environment':{'python_source_sha256':''}})
  proof={'manifest_sha256':'','source_digest':'','source_protocol_verified':True,'successful_command':True,'outputs':{str(path):s.sha256(path)},'adapter_binding_verified':False,'weights_verified':True};self.assertFalse(s.legacy_reuse('C',path,[r['id'] for r in self.rows],self.ref,proof)['reusable'])
 def test_merge_order_and_failures(self):
  a=self.root/'a.jsonl';b=self.root/'b.jsonl';s.manifest(a,[prediction('2'),{'id':'0','raw':'broken','status':'parse_failed','truncated':True}]);s.manifest(b,[prediction('1')]);s.save(str(a)+'.protocol.json',{});s.save(str(b)+'.protocol.json',{});dest=self.root/'merged';s.merge_sources(dest,['0','1','2'],[a,b],self.pp());rows=s.read_jsonl(dest/'predictions.jsonl');self.assertEqual([r['id'] for r in rows],['0','1','2']);self.assertEqual(rows[0]['status'],'parse_failed')
  with self.assertRaises(FileExistsError):s.merge_sources(dest,['0','1','2'],[a,b],self.pp())
 def test_duplicate_and_missing_merge_rejected(self):
  p=self.root/'a.jsonl';s.manifest(p,[prediction('0'),prediction('0')])
  with self.assertRaises(ValueError):s.merge_sources(self.root/'bad',['0'],[p],{})
 def test_incomplete_not_reused_corruption_not_silent(self):
  folder=self.root/'jobs/F-shard1/attempt-001';self.files(folder);self.assertIsNone(s.discover_done(self.root,self.spec,self.ref));s.save(folder/'done.json',{'spec_hash':s.digest(self.spec),'hashes':{n:s.sha256(folder/n) for n in ['predictions.jsonl','predictions.jsonl.protocol.json']}});self.assertEqual(s.discover_done(self.root,self.spec,self.ref),folder)
  with (folder/'predictions.jsonl').open('a') as f:f.write('\n')
  with self.assertRaisesRegex(ValueError,'corrupted'):s.discover_done(self.root,self.spec,self.ref)
 def test_done_protocol_mismatch_rejected(self):
  f=self.root/'job';self.files(f);pp=self.pp();pp['prompt_id']='P0';(f/'predictions.jsonl.protocol.json').write_text(json.dumps(pp));s.save(f/'done.json',{'spec_hash':s.digest(self.spec),'hashes':{n:s.sha256(f/n) for n in ['predictions.jsonl','predictions.jsonl.protocol.json']}})
  with self.assertRaises(ValueError):s.validate_done(f,self.spec,self.ref)
 def test_paired_statistics_and_failure_penalty(self):
  ids=['a','b','c'];truth={i:target() for i in ids};pred={c:{i:prediction(i) for i in ids} for c in 'ABCDEF'};pred['B']['a']={'id':'a','raw':'bad','status':'parse_failed'};rows,archive=s.bootstrap(truth,pred,ids,replicates=100,seed=42);self.assertEqual(len(rows),90)
  ba=next(r for r in rows if r['contrast']=='B-A' and r['metric']=='name_micro_f1');self.assertLess(ba['estimate'],0)
  for row in rows:
   if row['contrast'] in ['F-D','F-C','D-C','E-C','F-E','C-A']:self.assertEqual(row['estimate'],0);self.assertEqual(row['ci95_low'],0);self.assertEqual(row['ci95_high'],0)
  self.assertEqual(archive['indices'].shape,(100,3))
 def test_all_original_metrics_cpu_synthetic(self):
  ids=['a','b'];truth={i:target() for i in ids};pred={c:{'a':prediction('a'),'b':{'id':'b','raw':'bad','status':'parse_failed'}} for c in 'ABCDEF'};result=s.evaluate_population(truth,pred,ids)
  self.assertEqual(result['A']['structured']['samples'],2);self.assertEqual(result['A']['structured']['parse_failed'],1);self.assertEqual(set(result['A']['text']['scores']),set(s.TEXT_METRICS));self.assertEqual(result['A']['structured']['totals']['total_weight_g']['count'],2)
 def test_scheduler_resume_global_three_workers(self):
  prepared=self.root/'prepared';prepared.mkdir();s.save(prepared/'qwen.json',{});out=self.root/'out';out.mkdir();specs=[{**self.spec,'id':f'F-shard{i}'} for i in range(6)];calls=[];owner=self
  class Fake:
   pid=99999999
   def __init__(self,argv,**kwargs):
    calls.append(argv);folder=Path(argv[3]);spec=next(x for x in specs if x['id']==folder.parent.name);owner.files(folder,spec)
   def poll(self):return 0
  plan={'data_root':'data','reference_protocol':self.ref};done=s.schedule(specs,out,prepared,plan,spawn=Fake,sample=lambda:{'gpu':'mock'});self.assertEqual(len(done),6);self.assertEqual(len(calls),6);s.schedule(specs,out,prepared,plan,spawn=Fake,sample=lambda:{'gpu':'mock'});self.assertEqual(len(calls),6)
 def test_safe_interruption_and_resume_incomplete_attempt(self):
  prepared=self.root/'prepared';prepared.mkdir();s.save(prepared/'qwen.json',{});out=self.root/'out';out.mkdir();specs=[{**self.spec,'id':f'F-shard{i}'} for i in range(2)];owner=self;calls=[]
  class Fake:
   pid=99999999
   def __init__(self,argv,**kwargs):
    calls.append(argv)
    if len(calls)==2:raise KeyboardInterrupt('test interruption')
    folder=Path(argv[3]);spec=next(x for x in specs if x['id']==folder.parent.name);owner.files(folder,spec)
   def poll(self):return 0
  plan={'data_root':'data','reference_protocol':self.ref}
  with self.assertRaises(KeyboardInterrupt):s.schedule(specs,out,prepared,plan,spawn=Fake,sample=lambda:{'gpu':'mock'})
  first=list((out/'jobs/F-shard0').glob('attempt-*'))[0];before=s.sha256(first/'predictions.jsonl')
  calls.clear()
  class Success:
   pid=99999999
   def __init__(self,argv,**kwargs):
    folder=Path(argv[3]);spec=next(x for x in specs if x['id']==folder.parent.name);owner.files(folder,spec)
   def poll(self):return 0
  done=s.schedule(specs,out,prepared,plan,spawn=Success,sample=lambda:{'gpu':'mock'});self.assertEqual(len(done),2);self.assertEqual(s.sha256(first/'predictions.jsonl'),before);self.assertEqual(len(list((out/'jobs/F-shard0').glob('attempt-*'))),2)
 def test_end_to_end_mock506_and_idempotent_resume(self):
  prepared=self.root/'prepared';prepared.mkdir();rows=[{'id':str(i),'image':f'{i}.png'} for i in range(506)];s.manifest(prepared/'test506.jsonl',rows);s.manifest(prepared/'test_supplement.jsonl',rows[12:]);s.save(prepared/'excluded_diagnostic_ids.json',{'excluded_ids':[str(i) for i in range(12)]});s.save(prepared/'qwen.json',{})
  for i,part in enumerate(s.split_rows(rows)):s.manifest(prepared/f'shard{i+1}.jsonl',part)
  annotations=self.root/'truth.jsonl';s.manifest(annotations,[{'dish_id':r['id'],'target':target()} for r in rows]);cells=s.matrix('/l0','/l1');reuse={}
  for c in ['A','C']:
   folder=self.root/f'legacy{c}';folder.mkdir();s.manifest(folder/'predictions.jsonl',[prediction(r['id']) for r in rows]);s.save(folder/'predictions.jsonl.protocol.json',{'legacy':True});reuse[c]={'reusable':True,'path':str(folder/'predictions.jsonl')}
  plan={'cells':cells,'reuse':reuse,'pending_groups':['B','D','E','F'],'reference_protocol':self.ref,'data_root':'data','runtime_versions':{},'annotation':str(annotations),'supplement_count':494}
  (prepared/'plan.json').write_text(json.dumps(plan));out=self.root/'full_run'
  def fake_schedule(specs,*args):
   done={}
   for spec in specs:
    folder=self.root/'fake_jobs'/spec['id']
    if not folder.exists():self.files(folder,spec)
    done[spec['id']]=folder
   return done
  with patch('torch.cuda.is_available',return_value=True),patch.object(s,'checked_plan',return_value=plan),patch.object(s,'schedule',side_effect=fake_schedule),patch('foodlens.caption_metrics.check_metric_dependencies'),patch('foodlens.caption_metrics.score_record_texts',return_value={'scores':dict.fromkeys(s.TEXT_METRICS,0)}):
   s.execute(prepared,out);before=s.sha256(out/'matrix/F/predictions.jsonl');s.execute(prepared,out,resume=True);self.assertEqual(s.sha256(out/'matrix/F/predictions.jsonl'),before)
   with self.assertRaises(FileExistsError):s.execute(prepared,out)
  self.assertTrue((out/'results/comparison506.csv').exists());self.assertTrue((out/'results/comparison_supplement.csv').exists());self.assertEqual(len(json.loads((out/'results/full506_paired_bootstrap.json').read_text())['results']),90);self.assertEqual(json.loads((out/'status.json').read_text())['status'],'completed')
 def test_execute_no_cpu_inference_fallback(self):
  with patch('torch.cuda.is_available',return_value=False),patch.object(s,'schedule') as scheduler:
   with self.assertRaisesRegex(RuntimeError,'CUDA GPU required'):s.execute(self.root/'missing',self.root/'out')
   scheduler.assert_not_called()
 def test_prepared_tamper_rejected(self):
  s.save(self.root/'plan.json',{'prepared_file_hashes':{'manifest.jsonl':'bad'},'frozen_files':{}})
  with self.assertRaises(ValueError):s.checked_plan(self.root)
if __name__=='__main__':unittest.main()
