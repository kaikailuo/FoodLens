"""Model B CE versus mixed SCST; 300-step paired screening, resumable checkpoints."""
import os
os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"]="1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import sys,copy,json,time,pathlib,hashlib,random,shutil,traceback,fcntl
from dataclasses import asdict
from collections import defaultdict
from functools import partial
from itertools import islice
ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import _ce_helpers as H
H.BASE=ROOT.parent/"required-20261125-accelerated/caption-b/best.pt"
import numpy as np
import torch
from torch.utils.data import DataLoader
from foodlens.scst import scst_loss
from foodlens.caption_metrics import CiderDReward
from foodlens.runtime import write_json,write_jsonl,append_log,autocast,to_device,environment
START=time.monotonic()
def status(state,**kw):
 write_json(ROOT/"status.json",dict(state=state,updated_at=H.now(),seconds=time.monotonic()-START,**kw))
def grad_stats(ce,rl,eta,params):
 a=torch.autograd.grad((1-eta)*ce,params,retain_graph=True,allow_unused=True)
 b=torch.autograd.grad(eta*rl,params,retain_graph=True,allow_unused=True)
 aa=sum(float(x.detach().double().square().sum()) for x in a if x is not None)
 bb=sum(float(x.detach().double().square().sum()) for x in b if x is not None)
 ab=sum(float((x.detach().double()*y.detach().double()).sum()) for x,y in zip(a,b) if x is not None and y is not None)
 return dict(weighted_ce_gradient_norm=aa**.5,weighted_rl_gradient_norm=bb**.5,
             gradient_cosine=ab/max((aa*bb)**.5,1e-30))
def step(model,opt,batch,eta,reward,vocab,update,diagnose=False):
 opt.zero_grad(set_to_none=True);model.train()
 with autocast(torch.device("cuda"),"bf16"):
  ce=H.token_loss(model(batch["images"],batch["inputs"]),batch["targets"])
  rl=None;rows=[]
  if eta:
   # Separate policy sampling from augmentation and CE dropout RNG streams.
   with torch.random.fork_rng(devices=[0]):
    torch.manual_seed(900000+update)
    rl,rows=scst_loss(model,batch["images"],batch["ids"],reward,vocab=vocab,max_tokens=64,gru_cache_enabled=False)
  loss=(1-eta)*ce+(eta*rl if eta else 0)
  assert torch.isfinite(loss)
 info={"update":update,"ce_loss":float(ce.detach()),"rl_loss":float(rl.detach()) if rl is not None else None,
       "mixed_loss":float(loss.detach()),"batch_ids":batch["ids"]}
 if eta and diagnose:
  info.update(grad_stats(ce,rl,eta,[p for p in model.parameters() if p.requires_grad]))
 loss.backward()
 norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
 opt.step()
 info["gradient_norm"]=float(norm)
 if rows:
  info["sample_reward_mean"]=float(np.mean([x["reward"] for x in rows]))
  info["greedy_reward_mean"]=float(np.mean([x["baseline_reward"] for x in rows]))
  info["advantage_mean"]=float(np.mean([x["advantage"] for x in rows]))
 return info,rows
