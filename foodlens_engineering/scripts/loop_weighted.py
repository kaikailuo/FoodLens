"""Supervised caption continuation with training-only token weights."""

import argparse
import json
from pathlib import Path
import time
import torch
import torch.nn.functional as F

from foodlens.runtime import write_json
from foodlens.vit_caption import ViTCaptioner
from scripts.ensemble import sha
from scripts.rgb_probe import train_rows
from scripts.vit_caption import features, language, normalize


def token_weights(seq, size):
    rows = torch.arange(len(seq))[:, None].expand_as(seq)
    seen = torch.zeros((len(seq), size), dtype=torch.bool)
    seen[rows, seq] = True
    df = seen.float().sum(0)
    idf = ((len(seq) + 1) / (1 + df)).log()
    w = (idf / 4.0).clamp(0.55, 1.75)
    w[:4] = 1.0
    return w


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(args.config.read_text())
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    ids, grid, image, hashes = features(args, "train", ck["config"]["dual_grid"])
    if ids != ck["train_ids"] or hashes != ck["protocol"]["features"] or "continuation" in ck:
        raise ValueError("expected original supervised checkpoint")
    rows = train_rows(args, "caption", ids)
    vocab, names, lookup, labels, seq = language(rows, ck["config"])
    if vocab.tokens != ck["vocab"] or ck["lookup"] != lookup or not torch.equal(ck["names"], names):
        raise ValueError("vocabulary changed")
    weights = token_weights(seq, len(vocab)).cuda()
    (x, z), _ = normalize(None, [grid, image], ck["stats"])
    x, z, labels, seq = [v.cuda() for v in (x, z, labels, seq)]
    model = ViTCaptioner(ck["config"], len(vocab), ck["names"], *ck["dimensions"])
    model.load_state_dict(ck["model"])
    model.cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    generator = torch.Generator().manual_seed(cfg["seed"])
    order = torch.randperm(len(ids), generator=generator)
    if cfg["batch"] * cfg["steps"] > len(ids):
        raise ValueError("unexpected number of steps")
    start = time.monotonic()
    for step, cpu in enumerate(order[: cfg["steps"] * cfg["batch"]].split(cfg["batch"]), 1):
        torch.manual_seed(cfg["seed"] + step)
        idx = cpu.cuda()
        s = seq[idx]
        end = int(s.ne(0).sum(1).max())
        tgt = s[:, 1:end]
        opt.zero_grad(set_to_none=True)
        logits = model(s[:, : end - 1], model.memory(x[idx], z[idx], labels[idx]))
        ce = F.cross_entropy(
            logits.flatten(0, 1),
            tgt.flatten(),
            ignore_index=0,
            reduction="none",
            label_smoothing=ck["config"]["label_smoothing"],
        )
        w = weights[tgt.flatten()].masked_fill(tgt.flatten() == 0, 0.0)
        loss = (ce * w).sum() / w.sum().clamp_min(1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 100 == 0:
            print(step, float(loss.detach()), time.monotonic() - start, flush=True)
    ck["model"] = model.state_dict()
    ck["continuation"] = dict(
        mode="token_weighted_ce",
        config=cfg,
        checkpoint=sha(args.checkpoint),
        vocabulary=sha(args.rgb / "training/caption.jsonl"),
        features=hashes,
    )
    with (args.out / "final.pt").open("xb") as stream:
        torch.save(ck, stream)
    write_json(args.out / "protocol.json", ck["continuation"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("rgb", "features", "grid", "checkpoint", "config", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    main(p.parse_args())
