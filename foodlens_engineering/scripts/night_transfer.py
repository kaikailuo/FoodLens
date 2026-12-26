"""Same Hybrid trainer, cached deterministic transforms and isolated source construction."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
import torch
from torchvision.transforms import RandomHorizontalFlip

from foodlens import training as t
from foodlens.data import NutritionDataset, sha256
from foodlens.checkpoint import seed_everything
from foodlens.models import transfer_visual_backbone
from foodlens.runtime import write_json
from scripts.check_visual_transfer import compare


class CachedRGB(NutritionDataset):
    """Cache immutable normalized center crops, keep a fresh random flip per access."""
    def __init__(self, *args, train_transform=False, **kwargs):
        super().__init__(*args, train_transform=False, **kwargs)
        self.augment = RandomHorizontalFlip() if train_transform else None
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=5) as pool:
            self.rgb = list(pool.map(super().__getitem__, range(len(self))))
        print('RGB cached', len(self.rgb), time.monotonic()-start, flush=True)

    def __getitem__(self, i):
        x = self.rgb[i]
        return dict(x, image=self.augment(x["image"])) if self.augment else x


def signatures(model):
    def digest(cnn):
        h = hashlib.sha256()
        for k,v in sorted(model.state_dict().items()):
            if k.startswith('visual.features.') == cnn:
                h.update(k.encode())
                h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    return dict(cnn=digest(True), head=digest(False),
                rng=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest())


def check(data, out, cfg, source):
    train = NutritionDataset(data/'annotations/train.jsonl',data,split='train')
    val = NutritionDataset(data/'annotations/val.jsonl',data,split='val')
    image = NutritionDataset(data/'annotations/train.jsonl',data,split='train',train_transform=True)
    flip = RandomHorizontalFlip()
    for i in range(16):
        torch.manual_seed(i)
        a = image[i]['image']
        torch.manual_seed(i)
        assert torch.equal(a,flip(train[i]['image']))
    network,_,ck = t.restore_model(source)
    meta = ck["metadata"]
    assert (meta["model_family"],meta["checkpoint_role"],meta["train_config"]["method"]) == ('B','best','ce')
    assert meta["input_hashes"]["manifest"] == sha256(data/'caption_manifest.jsonl')
    epochs = [json.loads(l) for l in (source.parent/'epochs.jsonl').read_text().splitlines()]
    best = [r for r in epochs if r["improved"]][-1]
    assert best["update"] == ck["step"]
    initial = Path(os.environ['TORCH_HOME'])/'hub/checkpoints/resnet18-f37072fd.pth'
    changed = compare(ck['model'],torch.load(initial,weights_only=True,map_location='cpu'))
    assert changed['changed'] and all(k.startswith('layer4.') for k in changed['changed'])
    assert sha256(initial).startswith('f37072fd')
    result = dict(source=sha256(source),initial=sha256(initial),epoch=best['epoch'],
                  monitor=meta['train_config']['monitor'],step=ck['step'],weights=changed,flip_checks=16)
    for name in ['h0','h1']:
        seed_everything(cfg.seed)
        model = t.build_model('hybrid',len(t.IngredientVocabulary.fit(train.rows)),cfg.model,loading=name=='h1')
        if name=='h1':
            transfer_visual_backbone(network,model)
        model.initialize_regression(t.TrainStatistics.fit(train.rows))
        result[name] = signatures(model)
    for field in ['head','rng']:
        assert result['h0'][field] == result['h1'][field]
    assert result['h0']['cnn'] != result['h1']['cnn']
    write_json(out/'transfer-initial.json',result)
    print(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm',choices=['check','h0','h1','h2'])
    arm = p.parse_args().arm
    data,out,old = (Path(os.environ[k]) for k in ('DATA','OUT','R'))
    source = old/'visual/b/best.pt'
    cfg = t.load_train_config(out/'configs'/('hybrid-unfreeze.json' if arm=='h2' else 'hybrid-frozen.json'))
    if arm == 'check':
        return check(data,out,cfg,source)
    expect = json.loads((out/'transfer-initial.json').read_text())
    assert sha256(source) == expect['source']
    def audit(model):
        got = signatures(model)
        assert got == expect['h0' if arm=='h0' else 'h1'], (got, expect)
        write_json(out/arm/'initial.json',got)
    print(t.run_training(cfg,data_root=data,out=out/arm,train_annotations=data/'annotations/train.jsonl',
                         val_annotations=data/'annotations/val.jsonl',initialize=None if arm=='h0' else source,
                         matched_hybrid=(CachedRGB,audit)))


if __name__=='__main__':
    main()
