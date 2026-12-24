"""Frozen train-concept entity proxy and standard-form CLIPScore (not RefCLIPScore)."""
import os
import re,json,hashlib,unicodedata
from pathlib import Path
from functools import lru_cache
from collections import Counter
import numpy as np
import torch
from PIL import Image

ROOT=Path(__file__).resolve().parent
EXCLUDE=set('food dish plate course side center centre round spread cut piece slice white red green yellow brown pink black purple medium clear head top bottom leaf water cup stick wedge mixture filling serving chunk bit crumb'.split())
CONTAINERS=set('plate plates bowl bowls cup cups dish dishes glass glasses container containers color colour colored coloured table background'.split())
EXTRA={'tofu':'tofu','bean sprout':'bean sprout','spring onion':'scallion','green onion':'scallion','scallion':'scallion','cilantro':'coriander','coriander':'coriander','garbanzo bean':'chickpea','chickpea':'chickpea','aubergine':'eggplant','eggplant':'eggplant','courgette':'zucchini','zucchini':'zucchini','bell pepper':'bell pepper','chili pepper':'chili pepper','chilli pepper':'chili pepper','natto':'natto','arancini':'arancini','lo mein':'lo mein','mee':'mee','carpaccio':'carpaccio','sambar':'sambar','es campur':'es campur'}

def words(text):return re.findall(r"[a-z]+",unicodedata.normalize('NFKD',text).encode('ascii','ignore').decode().lower())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,x):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp')
 q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False));q.replace(p)

class Entities:
 def __init__(self,path):
  self.meta=json.loads(Path(path).read_text());self.mapping=self.meta['mapping']
  from nltk.corpus import wordnet as wn
  self.wn=wn
 @lru_cache(maxsize=100000)
 def lemma(self,w):return self.wn.morphy(w,self.wn.NOUN) or w
 @lru_cache(maxsize=100000)
 def extract(self,text):
  import nltk
  raw=words(text);ts=[self.lemma(w) for w in raw];tags=nltk.pos_tag(raw);found=set();i=0
  while i<len(ts):
   matched=False
   for n in range(min(4,len(ts)-i),0,-1):
    phrase=' '.join(ts[i:i+n])
    if phrase in self.mapping:
     # Known food nouns often modify another noun ("chicken nuggets", "broccoli slaw").
     # Restrict POS gating to ambiguous adjective/food words, rather than dropping those foods.
     if n==1 and ts[i]=='sweet' and not tags[i][1].startswith('NN'):continue
     if n==1 and ts[i]=='orange' and i+1<len(ts) and ts[i+1] not in {'slice','wedge','segment','peel','juice','zest','rind','fruit','and','or','with'}:continue
     if n==1 and ts[i] in {'banana','grape'} and i+1<len(ts) and ts[i+1]=='leaf':continue
     if i+n<len(ts) and ts[i+n]=='sprout' and phrase.endswith('bean'):continue
     # Explicitly disambiguate common colour modifiers of non-food objects.
     if n==1 and ts[i] in {'orange','cream','chocolate'} and i+1<len(ts) and ts[i+1] in CONTAINERS:continue
     found.add(self.mapping[phrase]);i+=n;matched=True;break
   if not matched:i+=1
  return frozenset(found)
 def pair(self,caption,reference):
  p=self.extract(caption);g=self.extract(reference);tp=len(p&g)
  return {'precision':tp/len(p) if p else 0.,'recall':tp/len(g) if g else 0.,
          'f1':2*tp/(len(p)+len(g)) if p or g else 0.,'tp':tp,'predicted':len(p),'reference':len(g),
          'predicted_entities':sorted(p),'reference_entities':sorted(g)}

def build_entities(train,path,manifest_sha):
 assert train and all(r['split']=='train' for r in train)
 import nltk
 from nltk.corpus import wordnet as wn
 roots=[wn.synset('food.n.01'),wn.synset('food.n.02'),wn.synset('beverage.n.01')]
 food=set(roots)
 for root in roots:food.update(root.closure(lambda s:s.hyponyms()))
 candidates=Counter();tags=nltk.pos_tag_sents([words(r['caption']) for r in train])
 for tagged in tags:
  ts=[wn.morphy(w,wn.NOUN) or w for w,_ in tagged];seen=set()
  for i in range(len(ts)):
   for n in range(1,min(4,len(ts)-i)+1):
    if tagged[i+n-1][1].startswith('NN'):seen.add(' '.join(ts[i:i+n]))
  candidates.update(seen)
 mapping={};concepts={}
 for phrase,count in sorted(candidates.items()):
  if count<3 or phrase in EXCLUDE:continue
  syns=[s for s in wn.synsets(phrase.replace(' ','_'),pos=wn.NOUN) if s in food]
  if phrase=='cake':syns=[wn.synset('cake.n.03')]
  if not syns and phrase not in EXTRA:continue
  key=EXTRA.get(phrase,syns[0].name() if syns else phrase)
  mapping[phrase]=key
  if syns:concepts[key]={'synset':syns[0].name(),'definition':syns[0].definition(),'train_document_frequency':count}
 # Expand external WordNet synonyms only for concepts observed in training.
 for key,info in concepts.items():
  for alias in wn.synset(info['synset']).lemma_names():
   ts=[wn.morphy(w,wn.NOUN) or w for w in words(alias.replace('_',' '))];p=' '.join(ts)
   if 0<len(ts)<=4 and p not in EXCLUDE and min(map(len,ts))>=3:mapping.setdefault(p,key)
 for alias,key in EXTRA.items():
  if key in mapping.values():mapping[alias]=key
 # Collapse preparation/colour variants to the same food entity; attributes are evaluated separately.
 for phrase in list(mapping):
  ts=phrase.split()
  if phrase not in EXTRA and len(ts)>1 and all(x in {'fried','boiled','grated','chopped','sliced','red','white','black','green','purple','yellow','navy'} for x in ts[:-1]) and ts[-1] in mapping:
   mapping[phrase]=mapping[ts[-1]]
 mapping={p:k for p,k in mapping.items() if p not in EXCLUDE and (p in EXTRA or min(map(len,p.split()))>=3)}
 data={'version':'food-wordnet-train-nouns-v3','nltk_version':nltk.__version__,'wordnet_version':wn.get_version(),
       'manifest_sha256':manifest_sha,'fit_split':'train','min_training_document_frequency':3,
       'matching':'noun lemmatization; POS/context gates for ambiguous words; food noun modifiers retained; longest non-overlapping phrase; set entities; preparation/colour aliases collapsed except fixed food names; both-empty F1=0',
       'mapping':dict(sorted(mapping.items())),'concepts':concepts,'excluded':sorted(EXCLUDE),
       'limitation':'rule-based reference entity proxy; not annotated ingredient ground truth; polysemy and uncovered foods remain'}
 dump(path,data);return Entities(path)

class Clip:
 def __init__(self,model_dir):
  from transformers import CLIPModel,CLIPTokenizerFast,CLIPImageProcessor
  self.model=CLIPModel.from_pretrained(model_dir,local_files_only=True,attn_implementation='eager',torch_dtype=torch.float32).to('cuda').eval()
  self.model.requires_grad_(False)
  self.tokenizer=CLIPTokenizerFast.from_pretrained(model_dir,local_files_only=True)
  self.processor=CLIPImageProcessor.from_pretrained(model_dir,local_files_only=True)
  self.truncated=0
 @staticmethod
 def tensor(x):
  if isinstance(x,torch.Tensor):return x
  return x.pooler_output
 @torch.no_grad()
 def text(self,captions):
  all_features=[]
  for start in range(0,len(captions),64):
   texts=['A photo depicts '+x for x in captions[start:start+64]]
   untruncated=self.tokenizer(texts,padding=False,truncation=False)['input_ids']
   self.truncated+=sum(len(x)>77 for x in untruncated)
   batch=self.tokenizer(texts,padding=True,truncation=True,max_length=77,return_tensors='pt').to('cuda')
   feats=self.tensor(self.model.get_text_features(**batch)).float()
   all_features.append(torch.nn.functional.normalize(feats,dim=-1))
  return torch.cat(all_features)
 @torch.no_grad()
 def paths(self,rows,data_root):
  all_features=[]
  for start in range(0,len(rows),32):
   images=[]
   for r in rows[start:start+32]:
    with Image.open(Path(data_root)/r['image']) as im:images.append(im.convert('RGB'))
   batch=self.processor(images=images,return_tensors='pt').to('cuda')
   f=self.tensor(self.model.get_image_features(**batch)).float()
   all_features.append(torch.nn.functional.normalize(f,dim=-1))
  return torch.cat(all_features)
 @torch.no_grad()
 def training_images(self,images):
  # Reward sees exactly the same crop/flip as the caption model, with CLIP normalization.
  mean=images.new_tensor([.485,.456,.406])[None,:,None,None];std=images.new_tensor([.229,.224,.225])[None,:,None,None]
  pixels=(images*std+mean).clamp(0,1)
  cm=images.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None]
  cs=images.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
  f=self.tensor(self.model.get_image_features(pixel_values=(pixels-cm)/cs)).float()
  return torch.nn.functional.normalize(f,dim=-1)
 @torch.no_grad()
 def score(self,features,captions):
  t=self.text(captions)
  return (2.5*(features*t).sum(-1).clamp(min=0)).cpu().numpy()

def supplemental(entities,clip,rows,predictions,image_features):
 ids=[r['id'] for r in rows];captions=[predictions.get(i,{}).get('caption','') for i in ids]
 valid=[predictions.get(i,{}).get('status')=='ok' for i in ids]
 before=clip.truncated;scores=clip.score(image_features,captions);per={}
 for i,row,caption,ok,score in zip(ids,rows,captions,valid,scores):
  m=entities.pair(caption if ok else '',row['caption']);m['CLIPScore']=float(score) if ok and caption.strip() else 0.
  per[i]=m
 tp=sum(x['tp'] for x in per.values());pc=sum(x['predicted'] for x in per.values());rc=sum(x['reference'] for x in per.values())
 summary={'samples':len(ids),'entity_macro_F1':float(np.mean([x['f1'] for x in per.values()])),
  'entity_macro_precision':float(np.mean([x['precision'] for x in per.values()])),
  'entity_macro_recall':float(np.mean([x['recall'] for x in per.values()])),
  'entity_micro_F1':2*tp/(pc+rc) if pc+rc else 0.,'CLIPScore':float(np.mean([x['CLIPScore'] for x in per.values()])),
  'reference_entity_coverage':sum(x['reference']>0 for x in per.values())/len(ids),
  'prediction_entity_coverage':sum(x['predicted']>0 for x in per.values())/len(ids),
  'missing':sum(i not in predictions for i in ids),'failed':sum(not x for x in valid),'clip_text_truncated':clip.truncated-before}
 return {'summary':summary,'per_sample':per}

class Reward:
 def __init__(self,kind,entities,clip,cider,references,normalizers=None,scale=1.):
  self.kind=kind;self.entities=entities;self.clip=clip;self.cider=cider;self.references=references
  self.normalizers=normalizers or {'cider':1.,'entity':1.,'clip':1.};self.scale=scale;self.features=None;self.calls=[]
 def set_batch(self,ids,images,all_components=False):
  self.ids=ids;self.calls=[]
  self.features=self.clip.training_images(images) if all_components or self.kind=='cider-clip' else None
 def components(self,ids,captions,all_components=False):
  out={}
  if all_components or self.kind in {'cider','cider-entity','cider-clip'}:out['cider']=np.array(self.cider(ids,captions))
  if all_components or self.kind in {'entity','cider-entity'}:out['entity']=np.array([self.entities.pair(c,self.references[i])['f1'] for i,c in zip(ids,captions)])
  if all_components or self.kind=='cider-clip':
   assert ids==self.ids and self.features is not None
   out['clip']=self.clip.score(self.features,captions)
  return out
 def combine(self,components):
  names={'cider':['cider'],'entity':['entity'],'cider-entity':['cider','entity'],'cider-clip':['cider','clip']}[self.kind]
  return sum(components[n]/self.normalizers[n] for n in names)/len(names)*self.scale
 def __call__(self,ids,captions):
  comp=self.components(ids,captions);self.calls.append({k:v.tolist() for k,v in comp.items()})
  return self.combine(comp).tolist()
