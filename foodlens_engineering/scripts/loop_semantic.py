"""Train-only semantic calibration for whole-plate and overlapping crop evidence."""

import argparse
import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

from foodlens.runtime import write_json, write_jsonl
from scripts.ensemble import sha, indexed
from scripts.loop_records import mix, output
from scripts.loop_integrate import inputs
from scripts.rgb_probe import train_rows
from scripts.rgb_nutrition import targets


class CropHead(nn.Module):
    def __init__(self, width, prior):
        super().__init__()
        self.network = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(width, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.36),
            nn.Linear(384, len(prior)),
        )
        self.register_buffer("prior", prior.clamp(0.002, 0.99).logit())
        self.semantic = nn.Parameter(torch.tensor([0.2, 0.2]))

    def forward(self, views, similarities):
        z = self.network(views)
        global_features = z[:, :2].mean(1)
        local = torch.logsumexp(z[:, 2:] * 1.5, dim=1) / 1.5 - 0.92419624
        raw = (
            self.semantic[0] * similarities[:, :2].mean(1)
            + self.semantic[1] * similarities[:, 2:].max(1).values
        )
        return self.prior + global_features + 0.7 * local + raw


def fit(training, validation, labels, seed, dest):
    torch.manual_seed(seed)
    pairs = []
    stats = {}
    for key in ("features", "similarity"):
        a, b = [part[key].float().cuda() for part in (training, validation)]
        m, s = a.mean(0), a.std(0).clamp_min(1e-5)
        pairs.append([((q - m) / s).clamp(-8, 8) for q in (a, b)])
        stats[key] = (m, s)
    model = CropHead(pairs[0][0].shape[-1], labels.mean(0)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.035)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 32, eta_min=0.00006)
    for _ in range(32):
        for i in torch.randperm(len(labels), device=labels.device).split(96):
            pred = model(*[ab[0][i] for ab in pairs])
            loss = F.binary_cross_entropy_with_logits(pred, labels[i], reduction="none").sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
        schedule.step()
    path = dest / f"seed-{seed}.pt"
    with path.open("xb") as stream:
        torch.save(
            dict(parameters=model.state_dict(), stats=stats, seed=seed, names=training["names"]), stream
        )
    model.load_state_dict(torch.load(path, map_location="cuda", weights_only=True)["parameters"])
    model.eval()
    with torch.no_grad():
        return model(*[ab[1] for ab in pairs]).sigmoid().cpu()


def main(args):
    args.rgb = args.base / "locked-rgb"
    names, keys, sources, blocks, quantity, _, hashes = inputs(args.base, args.new, args.previous)
    train = list(indexed(args.rgb / "nutrition-train.jsonl"))
    if set(train) & set(keys):
        raise ValueError("overlapping image IDs")
    args.out.mkdir(exist_ok=False, parents=True)
    inputs_by_split = []
    for split, ids in (("train", train), ("val", keys)):
        path = args.crops / f"{split}.pt"
        meta = json.loads(path.with_suffix(".json").read_text())
        block = torch.load(path, map_location="cpu", weights_only=True)
        hashes[split] = sha(path)
        if (
            block["names"] != names
            or block["ids"] != ids
            or hashes[split] != meta["file_sha256"]
            or meta["source"] != sha(args.rgb / f"nutrition-{split}.jsonl")
        ):
            raise ValueError("wrong crop features")
        inputs_by_split.append(block)
    voc, y = targets(train_rows(args, "nutrition", train), "cuda")
    if voc != names:
        raise ValueError("wrong training vocabulary")
    preds = [fit(*inputs_by_split, y[:, : len(names)], s, args.out) for s in (42, 123, 777)]
    p = torch.stack(preds).mean(0).numpy()
    base = mix(blocks, [0.15, 0.15, 0.30, 0.40])
    totals = mix(blocks, [0.5, 0.5, 0, 0])["totals"]
    base["totals"] = 0.35 * totals + 0.65 * quantity["totals"]
    write_json(args.out / "crop_scores.json", dict(ids=keys, presence=p.tolist()))
    weights = {"light": 0.12, "medium": 0.25, "heavy": 0.50}
    for name, w in weights.items():
        merged = dict(base, presence=(1 - w) * base["presence"] + w * p)
        rows = output(names, merged, keys, sources, dict(threshold=0.18, minimum=0.75))
        write_jsonl(args.out / f"{name}.jsonl", rows)
    write_json(
        args.out / "protocol.json",
        dict(
            weights=weights,
            inputs=hashes,
            train=len(train),
            validation=len(keys),
            checkpoints={p.name: sha(p) for p in args.out.glob("*.pt")},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "new", "previous", "data", "out", "crops"):
        parser.add_argument("--" + key, type=Path, required=True)
    main(parser.parse_args())
