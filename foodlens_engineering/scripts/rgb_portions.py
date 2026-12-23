"""Patch-level, multi-task meal estimator using only training labels and frozen RGB grids."""
import json
import math
from pathlib import Path
from statistics import median

import torch
from torch import nn
import torch.nn.functional as F

from foodlens.ensemble import fuse_records
from foodlens.runtime import write_json, write_jsonl
from foodlens.schema import TOTAL_FIELDS, assemble
from scripts.ensemble import indexed, sha
from scripts.rgb_nutrition import support, targets
from scripts.rgb_probe import arguments, load_rgb, train_rows


class MealHead(nn.Module):
    def __init__(self, dim, local_dim, n, cfg, prevalence):
        super().__init__()
        width, drop = cfg["width"], cfg["dropout"]
        self.patch = nn.Sequential(nn.Dropout(drop), nn.Linear(local_dim, width), nn.LayerNorm(width), nn.GELU())
        self.meal = nn.Sequential(nn.Dropout(drop), nn.Linear(dim, width), nn.LayerNorm(width), nn.GELU())
        self.local = nn.Sequential(nn.Dropout(drop), nn.Linear(width, n))
        self.presence = nn.Sequential(nn.Dropout(drop), nn.Linear(width, n))
        self.mass = nn.Sequential(nn.Linear(2*width, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(drop),
                                  nn.Linear(width, n))
        self.totals = nn.Sequential(nn.Dropout(drop), nn.Linear(2*width, width//2), nn.LayerNorm(width//2),
                                    nn.GELU(), nn.Linear(width//2, len(TOTAL_FIELDS)))
        self.register_buffer("bias", prevalence.clamp(.002, .998).logit())

    def forward(self, images, grids):
        g = self.meal(images)
        patches = self.patch(grids)
        loc = self.local(patches)
        evidence = (torch.logsumexp(2*loc, dim=1) - math.log(loc.shape[1])) / 2
        logits = self.bias + self.presence(g) + evidence
        meal = torch.cat([g, patches.mean(1)], 1)
        return logits, self.mass(meal), self.totals(meal)


def representations(blocks, kinds):
    result = []
    for split in (0, 1):
        full = torch.cat([blocks[k, "global"][split] for k in kinds], dim=-1)
        patches = torch.cat([blocks[k, "grid"][split] for k in kinds], dim=-1)
        result.append((full, patches))
    normed, statistics = [], []
    for tr, val in zip(*result, strict=True):
        axes = tuple(range(tr.ndim-1))
        center, scale = tr.mean(axes), tr.std(axes).clamp_min(.0001)
        statistics.append((center, scale))
        normed.append(tuple(((x-center)/scale).clamp(-8, 8) for x in (tr, val)))
    return normed, statistics


def fit_predict(blocks, kinds, y, names, cfg, seed, output):
    n = len(names)
    torch.manual_seed(seed)
    ((tr, query), (local, query_local)), stats = representations(blocks, kinds)
    if local.device != y.device:
        tr, query = tr.to(y.device), query.to(y.device)
        local = local.to(y.device, dtype=torch.float16)
        query_local = query_local.to(y.device, dtype=torch.float16)
    labels, grams, totals = y.split([n, n, len(TOTAL_FIELDS)], dim=1)
    mean = grams.sum(0) / labels.sum(0).clamp_min(1)
    std = (((grams-mean).square()*labels).sum(0)/labels.sum(0).clamp_min(1)).sqrt().clamp_min(5.)
    center, scale = totals.mean(0), totals.std(0).clamp_min(1.)
    y_mass, y_total = (grams-mean)/std, (totals-center)/scale
    head = MealHead(tr.shape[-1], local.shape[-1], n, cfg, labels.mean(0)).to(y.device)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"], eta_min=.00005)
    logs = []
    for epoch in range(1, cfg["epochs"]+1):
        head.train()
        losses = []
        for i in torch.randperm(len(tr), device=tr.device).split(cfg["batch"]):
            view = torch.randint(tr.shape[1], (len(i),), device=tr.device)
            logit, mass, total = head(tr[i, view], local[i, view].float())
            cls = F.binary_cross_entropy_with_logits(logit, labels[i], reduction="none").sum(1).mean()
            portion = F.smooth_l1_loss(mass, y_mass[i], reduction="none") * labels[i]
            portion = portion.sum()/labels[i].sum().clamp_min(1)
            numeric = F.smooth_l1_loss(total, y_total[i])
            loss = cls + 2*portion + 4*numeric
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 4., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        scheduler.step()
        if epoch % 8 == 0:
            logs.append([epoch, float(torch.stack(losses).mean())])
    head.eval()
    path = output/f"seed-{seed}.pt"
    with path.open("xb") as f:
        torch.save(dict(parameters=head.state_dict(), kinds=kinds, vocabulary=names, seed=seed,
                        config=cfg, feature_stats=stats, dimensions=(tr.shape[-1], local.shape[-1]),
                        grid_cells=local.shape[2], half_local=local.dtype == torch.float16,
                        mass_stats=(mean, std), total_stats=(center, scale)), f)
    # Verify the saved state on the actual prediction path.
    state = torch.load(path, weights_only=True, map_location=y.device)
    head.load_state_dict(state["parameters"])
    with torch.no_grad():
        a, b, c = head(query.flatten(0, 1), query_local.flatten(0, 1).float())
        p, mass, total = [v.unflatten(0, query.shape[:2]).mean(1)
                          for v in (a.sigmoid(), (b*std+mean).clamp_min(.1), (c*scale+center).clamp_min(0))]
    print(seed, kinds, logs)
    return p, mass, total, logs


def fuse(names, prob, mass, totals, kernel, i, rows, cfg):
    base = fuse_records(rows)
    visual = {name: mass[j] for j, name in enumerate(names) if prob[j] >= cfg["threshold"]}
    if not visual:
        best = max(range(len(names)), key=prob.__getitem__)
        visual[names[best]] = mass[best]
    yield "neural", visual, totals
    if base["status"] != "ok":
        for key in ("fixed", "joint", "kernel", "neural_vote"):
            yield key, visual, totals
        return
    prior = base["record"]
    support_map = support(rows)
    old = {r["name"]: r["weight_g"] for r in prior["items"]}
    votes = [len(support_map.get(name, []))/base["valid_sources"] for name in names]
    for key, share in (("fixed", cfg["kernel_weight"]), ("joint", cfg["kernel_weight"]),
                       ("kernel", 1.), ("neural_vote", 0.)):
        alpha = cfg["vote_weight"]
        scores = [(1-alpha)*(share*kernel["presence"][i][j] + (1-share)*prob[j]) + alpha*v
                  for j, v in enumerate(votes)]
        ranking = sorted(range(len(names)), key=lambda j: (-scores[j], j))
        min_count = max(1, len(old))
        if key != "fixed":
            min_count = max(1, round(.7*len(old) + .3*sum(prob)))
        items = {}
        for j in ranking:
            if len(items) >= min_count and (key == "fixed" or scores[j] < cfg["threshold"]):
                break
            name = names[j]
            weight = share*kernel["mass"][i][j] + (1-share)*mass[j]
            if name in support_map:
                old_mass = old.get(name, median(support_map[name]))
                keep = .25 + .5*votes[j]
                weight = keep*old_mass + (1-keep)*weight
            items[name] = weight*min(1., .4 + 1.05*scores[j])
        numeric = []
        for j, field in enumerate(TOTAL_FIELDS):
            vision = share*kernel["totals"][i][j] + (1-share)*totals[j]
            fraction = cfg["total_shares"][j]
            numeric.append(fraction*vision + (1-fraction)*prior[field])
        yield key, items, numeric


def main():
    p = arguments()
    p.add_argument("--config", type=Path, default=Path("configs/rgb/portions.json"))
    p.add_argument("--kernel", type=Path, required=True)
    p.add_argument("--sources", type=Path, nargs="+", required=True)
    p.add_argument("--host-features", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(args.config.read_text())
    device = args.device
    if args.host_features:
        args.device = "cpu"
    train, query, blocks, hashes = load_rgb(args, "nutrition")
    args.device = device
    names, y = targets(train_rows(args, "nutrition", train), args.device)
    kernel = json.loads((args.kernel/"visual_scores.json").read_text())
    provenance = json.loads((args.kernel/"protocol.json").read_text())
    sources = [indexed(path) for path in args.sources]
    signatures = [sha(path) for path in args.sources]
    if (names != provenance["vocabulary"] or kernel["ids"] != query or hashes != provenance["features"]
            or any(set(q) != set(query) for q in sources) or signatures != provenance["sources"]):
        raise ValueError("incompatible model inputs")
    all_preds = []
    for k, seed in enumerate(cfg["seeds"]):
        kinds = args.encoders if k % 2 == 0 else ["siglip2"]
        all_preds.append(fit_predict(blocks, kinds, y, names, cfg, seed, args.out))
    prob, mass, totals = [torch.stack([r[k] for r in all_preds]).mean(0).tolist() for k in range(3)]
    outputs = {}
    for j, key in enumerate(query):
        for mode, items, values in fuse(names, prob[j], mass[j], totals[j], kernel, j,
                                        [s[key] for s in sources], cfg):
            record = assemble([dict(name=n, weight_g=g) for n, g in items.items()], [round(values[0]), *values[1:]])
            outputs.setdefault(mode, []).append(dict(id=key, record=record, status="ok"))
    for mode, rows in outputs.items():
        write_jsonl(args.out/f"{mode}.jsonl", rows)
    write_json(args.out/"protocol.json", dict(config=cfg, features=hashes, vocabulary=names, host_features=args.host_features,
               checkpoints={p.name: sha(p) for p in args.out.glob("seed-*.pt")},
               kernel=sha(args.kernel/"visual_scores.json"), sources=signatures, losses=[r[3] for r in all_preds]))
    write_json(args.out/"neural_scores.json", dict(ids=query, presence=prob, mass=mass, totals=totals))


if __name__ == "__main__":
    main()
