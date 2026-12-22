"""Paired CE optimizer-history x fixed-LR diagnostic; no test evaluation."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
import sys, json, time, copy, hashlib, random, shutil, traceback, fcntl
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from functools import partial
from itertools import islice
from dataclasses import asdict
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source"))
import numpy as np
import torch
from torch.utils.data import DataLoader
from foodlens.training import TrainConfig, restore_model, parameter_groups, validate
from foodlens.checkpoint import seed_everything, random_state, restore_random_state, save_checkpoint
from foodlens.data import CaptionManifestDataset, collate_caption, image_transform
from foodlens.runtime import runtime, autocast, to_device, write_json, write_jsonl, append_log, environment
from foodlens.losses import token_loss
from foodlens.text import tokenize
PRIOR = ROOT.parent / "scst-formal-20261203T001457"
DATA = ROOT.parents[2] / "data"
BASE = PRIOR / "ce-original/best.pt"
MANIFEST = PRIOR / "caption_manifest.jsonl"
START = time.monotonic()
def now(): return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def status(state, **kw):
    write_json(ROOT / "status.json", dict(state=state, updated_at=now(), seconds=time.monotonic()-START, **kw))
def small(result, predictions):
    t = result["text"]
    return {"loss": result["val_loss"], "samples": t["samples"], "scores": t["scores"],
            "missing": t["missing"], "failed": sum(p["status"] != "ok" for p in predictions.values()),
            "truncated": sum(p["truncated"] for p in predictions.values()),
            "mean_words": float(np.mean([len(tokenize(p["caption"])) for p in predictions.values()])),
            "repeated_trigram_rate": float(np.mean([has_repeat(p["caption"]) for p in predictions.values()]))}
def has_repeat(text):
    ts = tokenize(text); grams = [tuple(ts[i:i+3]) for i in range(len(ts)-2)]
    return len(grams) != len(set(grams))
def evaluate(model, ds, config, vocab, collator):
    state = random_state(); mode = model.training; start=time.monotonic()
    try:
        result, preds = validate(model, ds, collator, config, vocab, None, torch.device("cuda"))
        assert len(preds)==len(ds) and result["text"]["samples"]==len(ds)
        assert result["text"]["missing"]==0
        return result, preds, small(result,preds), time.monotonic()-start
    finally:
        restore_random_state(state); model.train(mode)
def create_optimizer(model, config, checkpoint, keep, lr):
    optimizer=torch.optim.AdamW(parameter_groups(model, config),weight_decay=config.weight_decay)
    assert len(optimizer.param_groups)==len(checkpoint["optimizer"]["param_groups"])
    for g,old in zip(optimizer.param_groups,checkpoint["optimizer"]["param_groups"]):
        assert g["name"]==old["name"] and len(g["params"])==len(old["params"])
    if keep: optimizer.load_state_dict(copy.deepcopy(checkpoint["optimizer"]))
    else:
        for g,old in zip(optimizer.param_groups,checkpoint["optimizer"]["param_groups"]):
            for k,v in old.items():
                if k not in {"params","lr","initial_lr"}: g[k]=copy.deepcopy(v)
    for g in optimizer.param_groups:
        g["lr"]=lr*(config.layer4_lr_multiplier if g["name"]=="backbone" else 1)
        g["initial_lr"]=g["lr"]
    return optimizer
