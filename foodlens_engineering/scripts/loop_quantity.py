"""Predict whole-meal amounts from patch contributions, optionally training on meal increments."""

import argparse
import json
from pathlib import Path
import time
import torch
from torch import nn
import torch.nn.functional as F

from foodlens.runtime import write_json
from scripts.loop_meal import inputs, normalize, target_stats
from scripts.rgb_probe import train_rows
from scripts.rgb_nutrition import targets
from scripts.ensemble import sha


def training_pairs(rows):
    """Adjacent training meals are eligible only if (ingredient, grams) is a strict subset."""
    if any(r["split"] != "train" for r in rows):
        raise ValueError("pair supervision requires training-only records")
    items = [{(v["name"], v["weight_g"]) for v in r["target"]["items"]} for r in rows]
    return [
        (i, i + 1)
        for i in range(len(items) - 1)
        if items[i]
        and items[i] < items[i + 1]
        and rows[i]["target"]["total_weight_g"] < rows[i + 1]["target"]["total_weight_g"]
    ]


class QuantityNet(nn.Module):
    def __init__(self, dims, prior, cfg):
        super().__init__()
        h, drop = cfg["width"], cfg["dropout"]

        def project(d):
            return nn.Sequential(nn.Dropout(drop), nn.Linear(d, h), nn.LayerNorm(h), nn.GELU())

        self.image = project(dims[0])
        self.local = project(dims[1])
        self.cls = nn.Sequential(nn.Dropout(drop), nn.Linear(h, len(prior)))
        self.context = nn.Sequential(nn.Linear(h, h), nn.LayerNorm(h), nn.GELU())
        self.density = nn.Sequential(nn.Linear(h, h // 2), nn.GELU(), nn.Linear(h // 2, 6))
        self.direct = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(2 * h, h // 2),
            nn.LayerNorm(h // 2),
            nn.GELU(),
            nn.Linear(h // 2, 6),
        )
        self.register_buffer("prior", prior.clamp(0.002, 0.998).logit())

    def forward(self, x, patch):
        q = self.local(patch)
        z = self.image(x)
        # Pool local contributions before comparing with observed meal totals.
        amount = F.softplus(self.density(q + 0.35 * self.context(z)[:, None]).float()).mean(1)
        direct = self.direct(torch.cat((q.mean(1), z), -1)).float()
        score = self.cls(q).float()
        cls = (
            torch.logsumexp(2 * score, 1) - torch.log(score.new_tensor(score.shape[1]))
        ) / 2 + self.prior
        return amount, direct, cls


def estimate(net, image, grid, center, scale):
    density, direct, cls = net(image, grid)
    scaled = density - center / scale
    return (0.55 * scaled + 0.45 * direct), scaled, direct, cls


def fit(args, cfg, seed, kinds, stats, data, labels, target, centers, pairs):
    shuffle = None
    if getattr(args, "shuffle_after", False):
        from scripts.night_shuffle import Shuffler, differences
        shuffle = Shuffler(args.shuffle_rows, seed)
    torch.manual_seed(seed)
    center, scale = centers
    (image, val), (local, patches) = data
    dims = image.size(-1), local.size(-1)
    net = QuantityNet(dims, labels.mean(0), cfg).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"], eta_min=0.00004)
    generator = torch.Generator(device=args.device).manual_seed(412 + seed)
    start = time.monotonic()
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        net.train()
        losses = []
        for i in torch.randperm(len(image), device=args.device, generator=generator).split(cfg["batch"]):
            v = torch.randint(image.size(1), (len(i),), device=args.device, generator=generator)
            if args.differences:
                a, b = pairs[torch.randint(len(pairs), (cfg["pair_batch"],), device=args.device)].T
                view = torch.randint(image.size(1), a.shape, device=args.device)
                batch = torch.cat((i, a, b))
                v = torch.cat((v, view, view))
            else:
                batch = i
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
                pred, direct, region, cls = estimate(
                    net, image[batch, v].float(), local[batch, v].float(), center, scale
                )
            y = target[batch]

            def reg(z):
                return 0.5 * F.mse_loss(z, y) + 0.5 * F.smooth_l1_loss(z, y, beta=0.4)

            loss = reg(pred) + 0.25 * reg(direct) + 0.25 * reg(region)
            loss += (
                0.05
                * F.binary_cross_entropy_with_logits(cls, labels[batch], reduction="none").sum(1).mean()
            )
            if args.differences:
                before, after = pred[len(i) :].chunk(2, 0)
                if shuffle is not None:
                    dp, dy = differences(before, after, target, a, b, shuffle(a, b, view))
                else:
                    dp, dy = after - before, target[b] - target[a]
                loss += cfg["pair_weight"] * F.smooth_l1_loss(dp, dy, beta=0.25)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        sched.step()
        if epoch % 10 == 0 or epoch == cfg["epochs"]:
            history.append([epoch, float(torch.stack(losses).mean()), time.monotonic() - start])
            print(seed, kinds, history[-1], flush=True)
    if shuffle is not None:
        write_json(args.out / f"shuffle-{seed}.json", dict(shuffle.stats))
    dest = args.out / f"seed-{seed}.pt"
    with dest.open("xb") as f:
        torch.save(
            dict(
                kinds=kinds,
                seed=seed,
                dims=dims,
                prior=labels.mean(0),
                config=cfg,
                parameters=net.state_dict(),
                stats=stats,
                targets=centers,
                history=history,
                differences=args.differences,
            ),
            f,
        )
    saved = torch.load(dest, map_location=args.device, weights_only=True)
    net.load_state_dict(saved["parameters"])
    net.eval()
    groups = []
    with torch.no_grad():
        for x, g in zip(val.split(64), patches.split(64), strict=True):
            p, _, _, cls = estimate(net, x.flatten(0, 1).float(), g.flatten(0, 1).float(), center, scale)
            groups.append(
                [
                    q.unflatten(0, x.shape[:2]).mean(1).cpu()
                    for q in ((p * scale + center).clamp_min(0), cls.sigmoid())
                ]
            )
    return [torch.cat(v) for v in zip(*groups, strict=True)]


def main(args):
    cfg = json.loads(args.config.read_text())
    args.out.mkdir(exist_ok=False, parents=True)
    (ids, query), arrays, hashes = inputs(args)
    train = train_rows(args, "nutrition", ids)
    if getattr(args, "shuffle_after", False):
        if not args.differences:
            raise ValueError("--shuffle-after requires --differences")
        args.shuffle_rows = train
        cfg["shuffle_after"] = True
    names, y = targets(train, args.device)
    labels, _, target, stats = target_stats(y, len(names))
    pairs = torch.tensor(training_pairs(train), device=args.device)
    records = []
    for kinds, seeds in [(args.encoders, cfg["seeds"][::2]), (["siglip2"], cfg["seeds"][1::2])]:
        if not seeds:
            continue
        norms, data = normalize(arrays, kinds, args.device)
        for seed in seeds:
            records.append(fit(args, cfg, seed, kinds, norms, data, labels, target, stats[2:], pairs))
        del norms, data
        torch.cuda.empty_cache()
    tot, prob = [torch.stack(v).mean(0) for v in zip(*records, strict=True)]
    write_json(
        args.out / "quantities.json",
        dict(ids=query, totals=tot[:, :5].tolist(), count=tot[:, 5].tolist(), presence=prob.tolist()),
    )
    write_json(
        args.out / "protocol.json",
        dict(
            config=cfg,
            features=hashes,
            train=len(ids),
            validation=len(query),
            vocabulary=names,
            pairs=len(pairs) if args.differences else 0,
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
    p.add_argument("--differences", action="store_true")
    p.add_argument("--shuffle-after", action="store_true")
    main(p.parse_args())
