"""Weak localisation of newly added ingredients from pairs of training meals."""

import argparse
import json
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from torch import nn
from foodlens.runtime import write_json
from scripts.loop_meal import inputs, normalize
from scripts.loop_quantity import training_pairs
from scripts.rgb_probe import train_rows
from scripts.rgb_nutrition import targets
from scripts.ensemble import sha


class IngredientNet(nn.Module):
    def __init__(self, dims, prior, cfg):
        super().__init__()
        width, drop = cfg["width"], cfg["dropout"]

        def trunk(d):
            return nn.Sequential(
                nn.Dropout(drop),
                nn.Linear(d, width),
                nn.LayerNorm(width),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(width, len(prior)),
            )

        self.local = trunk(dims[1])
        self.global_net = trunk(dims[0])
        self.register_buffer("prior", prior.clamp(0.002, 0.998).logit())

    def forward(self, x, grid):
        raw = self.local(grid).float()
        pooling = (torch.logsumexp(2.5 * raw, 1) - math.log(grid.size(1))) / 2.5
        score = pooling + 0.7 * self.global_net(x).float() + self.prior
        return score, raw


def local_loss(grid, patches, y):
    """Emphasise patches changed between two train images, with a soft spatial target."""
    before, after = grid.chunk(2, 0)
    left, right = y.chunk(2, 0)
    added = (right - left).clamp_min(0)
    change = 1 - F.cosine_similarity(before.float(), after.float(), dim=-1)
    spatial = (
        (change - change.mean(1, keepdim=True)) / change.std(1, keepdim=True).clamp_min(0.03)
    ).softmax(1)
    scores = (spatial.unsqueeze(2) * patches.chunk(2, 0)[1]).sum(1)
    per = -(added * F.log_softmax(scores, 1)).sum(1)
    return per.sum() / added.sum().clamp_min(1)


def fit(args, cfg, dims, y, grid_data, stats, seed, kinds, pairs):
    (tr, query), (g, g_query) = grid_data
    torch.manual_seed(seed)
    model = IngredientNet(dims, y.mean(0), cfg).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.04)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"], eta_min=0.00004)
    history = []
    start = time.monotonic()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        losses = []
        for idx in torch.randperm(len(tr), device=args.device).split(cfg["batch"]):
            n = cfg["pairs"]
            a, b = pairs[torch.randint(len(pairs), (n,), device=args.device)].T
            i = torch.cat((idx, a, b))
            v = torch.randint(tr.size(1), (len(idx) + n,), device=args.device)
            v = torch.cat((v, v[-n:]))
            x, patch = tr[i, v].float(), g[i, v].float()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
                score, raw = model(x, patch)
            labels = y[i]
            per_image = F.binary_cross_entropy_with_logits(score, labels, reduction="none").sum(1)
            weight = cfg.get("complex_weight", 1.)
            if weight != 1.:
                # Class membership from Train only. Normalize to preserve total batch weight.
                factors = 1 + (weight - 1) * (labels.sum(1) >= 5).float()
                cls = (per_image * factors).sum() / factors.sum()
            else:
                cls = per_image.mean()
            loss = cls
            if args.local:
                loss = loss + cfg["patch_weight"] * local_loss(
                    patch[-2 * n :], raw[-2 * n :], labels[-2 * n :]
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        scheduler.step()
        if epoch % 10 == 0 or epoch == cfg["epochs"]:
            history.append([epoch, float(torch.stack(losses).mean()), time.monotonic() - start])
            print(seed, kinds, history[-1], flush=True)
    dest = args.out / f"seed-{seed}.pt"
    with dest.open("xb") as stream:
        torch.save(
            dict(
                kinds=kinds,
                seed=seed,
                dims=dims,
                prior=y.mean(0),
                parameters=model.state_dict(),
                stats=stats,
                config=cfg,
                history=history,
                local=args.local,
            ),
            stream,
        )
    model.load_state_dict(torch.load(dest, map_location=args.device, weights_only=True)["parameters"])
    model.eval()
    out = []
    with torch.no_grad():
        for x, p in zip(query.split(64), g_query.split(64), strict=True):
            z, _ = model(x.flatten(0, 1).float(), p.flatten(0, 1).float())
            out.append(z.sigmoid().unflatten(0, x.shape[:2]).mean(1).cpu())
    return torch.cat(out)


def main(args):
    cfg = json.loads(args.config.read_text())
    args.out.mkdir(exist_ok=False, parents=True)
    (ids, query), arrays, hashes = inputs(args)
    rows = train_rows(args, "nutrition", ids)
    names, y = targets(rows, args.device)
    y = y[:, : len(names)]
    pairs = torch.tensor(training_pairs(rows), device=args.device)
    records = []
    for kinds, seeds in [(args.encoders, cfg["seeds"][::2]), (["siglip2"], cfg["seeds"][1::2])]:
        if not seeds:
            continue
        stats, data = normalize(arrays, kinds, args.device)
        dims = tuple(a[0].size(-1) for a in data)
        for seed in seeds:
            records.append(fit(args, cfg, dims, y, data, stats, seed, kinds, pairs))
        del stats, data
        torch.cuda.empty_cache()
    write_json(
        args.out / "presence.json", dict(ids=query, presence=torch.stack(records).mean(0).tolist())
    )
    write_json(
        args.out / "protocol.json",
        dict(
            vocabulary=names,
            config=cfg,
            pairs=len(pairs),
            local=args.local,
            features=hashes,
            train=len(ids),
            validation=len(query),
            checkpoints={p.name: sha(p) for p in args.out.glob("*.pt")},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "data", "rgb", "config"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--features", type=Path, nargs="+", required=True)
    p.add_argument("--encoders", nargs="+", default=["dinov2", "siglip2"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--local", action="store_true")
    main(p.parse_args())
