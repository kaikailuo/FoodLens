"""Portion estimates from local ingredient evidence, using only training labels."""

import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
import torch.nn.functional as F

from foodlens.runtime import write_json
from foodlens.schema import TOTAL_FIELDS
from scripts.ensemble import indexed, sha
from scripts.rgb_features import FILES, SPECS
from scripts.rgb_probe import train_rows
from scripts.rgb_nutrition import targets
from scripts.loop_views import VIEWS


class PortionNet(nn.Module):
    def __init__(self, global_dim, local_dim, prevalence, cfg):
        super().__init__()
        h, drop, n = cfg["width"], cfg["dropout"], len(prevalence)
        self.temperature = cfg["temperature"]

        def encode(d):
            return nn.Sequential(nn.Dropout(drop), nn.Linear(d, h), nn.LayerNorm(h), nn.GELU())

        self.global_net = encode(global_dim)
        self.patch_net = encode(local_dim)
        self.local = nn.Sequential(nn.Dropout(drop), nn.Linear(h, n))
        self.global_cls = nn.Sequential(nn.Dropout(drop), nn.Linear(h, n))
        self.portion = nn.Sequential(encode(2 * h), nn.Dropout(drop), nn.Linear(h, n))
        self.local_amount = nn.Linear(h, n)
        self.quantity = nn.Sequential(encode(2 * h), nn.Dropout(0.15), nn.Linear(h, 6))
        self.register_buffer("prior", prevalence.clamp(0.002, 0.998).logit())

    def forward(self, overview, grid):
        z = self.global_net(overview)
        p = self.patch_net(grid)
        pooled = torch.cat((z, p.mean(1)), dim=1)
        evidence = self.local(p).float()
        t = self.temperature
        local = (torch.logsumexp(t * evidence, dim=1) - math.log(grid.size(1))) / t
        score = self.prior + self.global_cls(z).float() + local
        # A separate weighted patch estimate for each ingredient.
        weights = (evidence.detach() * t).softmax(1)
        patch_amount = (weights * self.local_amount(p).float()).sum(1)
        grams = self.portion(pooled).float() + 0.45 * patch_amount
        return score, grams, self.quantity(pooled).float()


def inputs(args):
    ids, arrays, hashes = [], [], {}
    for split in ("train", "val"):
        path = args.rgb / f"nutrition-{split}.jsonl"
        rows = indexed(path)
        if any(set(row) != {"id", "image"} for row in rows.values()):
            raise ValueError("RGB-only inputs required")
        ids.append(list(rows))
        features = {}
        for k in args.encoders:
            blocks = []
            for index, folder in enumerate(args.features):
                filename = folder / f"{k}-nutrition-{split}.pt"
                ck = torch.load(filename, map_location="cpu", weights_only=True)
                hashes[f"{index}/{filename.name}"] = sha(filename)
                meta = ck["protocol"]
                if (
                    ck["ids"] != ids[-1]
                    or meta["spec"] != SPECS[k]
                    or meta["task"] != "nutrition"
                    or meta["manifest_sha256"] != sha(path)
                    or meta["kind"] != k
                    or meta["processor_sha256"] != FILES[k]["preprocessor_config.json"]
                    or meta["grid_side"] != 8
                    or (index > 0 and meta.get("views") != VIEWS)
                ):
                    raise ValueError("invalid cached inputs")
                blocks.append(ck)
            features[k] = (
                torch.cat([torch.cat((b["global"], b["mean"]), -1) for b in blocks], 1),
                torch.cat([b["grid"] for b in blocks], 1),
            )
        arrays.append(features)
    if set(ids[0]) & set(ids[1]):
        raise ValueError("training and validation ID overlap")
    return ids, arrays, hashes


def normalize(arrays, kinds, device):
    # Accumulate train-only means and variances in float32 by chunk.
    stats, data = [], []
    for col in (0, 1):
        a, b = [torch.cat([split[k][col] for k in kinds], -1) for split in arrays]
        sums = torch.zeros(a.size(-1), device=device)
        squares = torch.zeros_like(sums)
        for v in a.split(96):
            q = v.to(device=device, dtype=torch.float32).flatten(0, -2)
            sums += q.sum(0)
            squares += q.square().sum(0)
        n = a.numel() // a.size(-1)
        mean = sums / n
        scale = ((squares / n - mean.square()).clamp_min(1e-8)).sqrt()
        stats.append((mean, scale))
        data.append([])
        for v in (a, b):
            out = torch.empty_like(v, device=device, dtype=torch.float16)
            for target, source in zip(out.split(96), v.split(96), strict=True):
                x = source.to(device=device, dtype=torch.float32)
                target.copy_(((x - mean) / scale).clamp(-8, 8).half())
            if not torch.isfinite(out).all():
                raise ValueError("nonfinite grid")
            data[-1].append(out)
    return stats, data


def target_stats(y, n):
    labels, grams, totals = y.split((n, n, len(TOTAL_FIELDS)), 1)
    denom = labels.sum(0).clamp_min(1)
    mu = grams.sum(0) / denom
    sd = (((grams - mu).square() * labels).sum(0) / denom).sqrt().clamp_min(5)
    outputs = torch.cat((totals, labels.sum(1, keepdim=True)), 1)
    center, scale = outputs.mean(0), outputs.std(0).clamp_min(1)
    return labels, (grams - mu) / sd, (outputs - center) / scale, (mu, sd, center, scale)


@torch.inference_mode()
def predict(net, x, g, stats):
    net.eval()
    mean, std, center, scale = stats
    groups = []
    for batch, grid in zip(x.split(64), g.split(64), strict=True):
        logits, mass, totals = net(batch.flatten(0, 1).float(), grid.flatten(0, 1).float())
        outputs = (
            logits.sigmoid(),
            (mass * std + mean).clamp_min(0.1),
            (totals * scale + center).clamp_min(0),
        )
        groups.append([z.unflatten(0, batch.shape[:2]).mean(1) for z in outputs])
    return [torch.cat(part).cpu() for part in zip(*groups, strict=True)]


def fit(args, cfg, y, names, kinds, seed, data, stats):
    torch.manual_seed(seed)
    (tr, query), (grid, g_query) = data
    labels, grams, quantities, tstats = target_stats(y, len(names))
    dims = (tr.size(-1), grid.size(-1))
    model = PortionNet(*dims, labels.mean(0), cfg).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"], eta_min=0.00004)
    history = []
    start = time.monotonic()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        losses = []
        for ix in torch.randperm(len(tr), device=args.device).split(cfg["batch"]):
            v = torch.randint(tr.size(1), ix.shape, device=args.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
                score, amount, values = model(tr[ix, v].float(), grid[ix, v].float())
            p = labels[ix]
            cls = F.binary_cross_entropy_with_logits(score, p, reduction="none").sum(1)
            portion = (
                F.smooth_l1_loss(amount, grams[ix], reduction="none") * p
            ).sum() / p.sum().clamp_min(1)
            err = values - quantities[ix]
            numeric = 0.65 * F.smooth_l1_loss(values, quantities[ix]) + 0.35 * err.square().mean()
            loss = cls.mean() + cfg["portion_weight"] * portion + cfg["numeric_weight"] * numeric
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        sched.step()
        if epoch % 10 == 0 or epoch == cfg["epochs"]:
            history.append(
                [epoch, float(torch.stack(losses).mean()), round(time.monotonic() - start, 2)]
            )
            print(seed, kinds, history[-1], flush=True)
    dest = args.out / f"seed-{seed}.pt"
    with dest.open("xb") as stream:
        torch.save(
            dict(
                kinds=kinds,
                seed=seed,
                parameters=model.state_dict(),
                config=cfg,
                dimensions=dims,
                prevalence=labels.mean(0),
                target_stats=tstats,
                feature_stats=stats,
                names=names,
                history=history,
            ),
            stream,
        )
    saved = torch.load(dest, map_location=args.device, weights_only=True)
    model.load_state_dict(saved["parameters"])
    return predict(model, query, g_query, saved["target_stats"])


def main(args):
    cfg = json.loads(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    (ids, query), arrays, hashes = inputs(args)
    names, y = targets(train_rows(args, "nutrition", ids), args.device)
    records, signatures = [], {}
    for kinds, group in [(args.encoders, cfg["seeds"][::2]), (["siglip2"], cfg["seeds"][1::2])]:
        if not group:
            continue
        stats, data = normalize(arrays, kinds, args.device)
        for seed in group:
            records.append(fit(args, cfg, y, names, kinds, seed, data, stats))
            signatures[str(seed)] = sha(args.out / f"seed-{seed}.pt")
        del stats, data
        torch.cuda.empty_cache()
    p, m, v = [torch.stack(part).mean(0) for part in zip(*records, strict=True)]
    write_json(
        args.out / "neural_scores.json",
        dict(
            ids=query,
            presence=p.tolist(),
            mass=m.tolist(),
            totals=v[:, :5].tolist(),
            count=v[:, 5].tolist(),
        ),
    )
    write_json(
        args.out / "protocol.json",
        dict(
            config=cfg,
            vocabulary=names,
            checkpoints=signatures,
            features=hashes,
            train=len(ids),
            validation=len(query),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "data", "rgb", "config"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--features", type=Path, nargs="+", required=True)
    parser.add_argument("--encoders", nargs="+", default=["dinov2", "siglip2"])
    parser.add_argument("--device", default="cuda")
    main(parser.parse_args())
