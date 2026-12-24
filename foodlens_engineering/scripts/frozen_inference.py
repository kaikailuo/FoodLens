"""Apply exactly one preselected caption and meal policy. No reference-file arguments."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from foodlens.runtime import write_jsonl, write_json
from foodlens.schema import assemble
from scripts.ensemble import indexed, sha
from scripts.frozen_test import load_lock, read, require
from scripts.rgb_features import SPECS, FILES
from scripts.rgb_portions import fuse
from scripts.rgb_probe import classify, train_rows
from scripts.rgb_restore import apply_head
from scripts.rgb_text import class_text
from scripts.vit_caption import predict


def cache(scratch, root, area, kind, task):
    path = scratch/area/f"{kind}-{task}-test.pt"
    require(sha(path) == read(root/"features.json")[str(path.relative_to(scratch))], "feature hash")
    manifest = root/"rgb"/f"{task}-test.jsonl"
    block = torch.load(path, map_location="cpu", weights_only=True)
    meta = block["protocol"]
    require(block["ids"] == list(indexed(manifest)) and meta["manifest_sha256"] == sha(manifest)
            and meta["task"] == task and meta["spec"] == SPECS[kind]
            and meta["processor_sha256"] == FILES[kind]["preprocessor_config.json"], "wrong cache")
    return block


@torch.no_grad()
def caption(plan, root, scratch):
    x = Path(plan["validation"])
    ids = list(indexed(root/"rgb/caption-test.jsonl"))
    frozen = read(x/"cap-text/probe/protocol.json")
    rgb = x/"locked-rgb"
    train = list(indexed(rgb/"caption-train.jsonl"))
    rows = train_rows(SimpleNamespace(rgb=rgb), "caption", train)
    names = sorted({r["category"] for r in rows})
    lookup = {name: i for i, name in enumerate(names)}
    labels = torch.tensor([lookup[r["category"]] for r in rows], device="cuda")
    require(len(names) == frozen["classes"] and not set(ids).intersection(train), "train alignment")
    pairs = {}
    for kind in ("clip", "dinov2", "siglip2"):
        path = x/"features"/f"{kind}-caption-train.pt"
        require(sha(path) == frozen["features"][path.name], "changed Train images")
        a = torch.load(path, map_location="cpu", weights_only=True)
        require(a["ids"] == train, "training ID mismatch")
        b = cache(scratch, root, "features", kind, "caption")
        for field in ("global", "mean"):
            pairs[kind, field] = [v[field].to("cuda", dtype=torch.float32) for v in (a, b)]
    # The closed-form Train projection and nearest-neighbour bank use the original
    # features. Temperature and coefficients were fitted before seeing Test.
    prototypes = class_text(Path(plan["encoders"]["siglip2"]), names, "cuda")
    outputs = classify(pairs, labels, len(names))
    outputs["siglip2-text"] = pairs["siglip2", "global"][1][:, 0] @ prototypes.T
    weights = frozen["coefficients"]
    require(list(outputs) == list(weights), "classification terms changed")
    scores = sum(weights[key]*value for key, value in outputs.items())
    require(torch.isfinite(scores).all(), "invalid classification")
    probs, top = scores.softmax(1).topk(5, dim=1)
    dest = root/"categories.jsonl"
    require(not dest.exists(), "existing classifications")
    write_jsonl(dest, (dict(id=k, categories=[names[j] for j in ix], confidence=pr)
                       for k, ix, pr in zip(ids, top.tolist(), probs.tolist(), strict=True)))
    beam = root/"beam"
    beam.mkdir(exist_ok=False)
    weights = [x/name for name in plan["caption"]["models"]]
    predict(SimpleNamespace(checkpoint=weights[0], also=weights[1:], split="test", rgb=root/"rgb",
                            features=scratch/"features", grid=scratch/"grid", categories=dest,
                            beams=plan["caption"]["beams"], device="cuda", out=beam))


@torch.inference_mode()
def meal_head(plan, root, scratch, area):
    models = Path(plan["validation"])/f"saved-{area}"
    meta = read(models/"protocol.json")
    blocks, draws = {}, []
    for seed in plan["nutrition"]["seeds"]:
        path = models/f"seed-{seed}.pt"
        require(sha(path) == meta["checkpoints"][path.name], "checkpoint mismatch")
        state = torch.load(path, map_location="cuda", weights_only=True)
        require(state["vocabulary"] == meta["vocabulary"] and state["seed"] == seed
                and state["config"] == meta["config"], "checkpoint setup mismatch")
        for kind in state["kinds"]:
            if kind not in blocks:
                block = cache(scratch, root, area, kind, "nutrition")
                blocks[kind] = {k: block[k].to("cuda", dtype=torch.float32) for k in ("global", "grid")}
        draws.append(apply_head(state, blocks, "cuda"))
    p, m, t = [torch.stack([d[i] for d in draws]).mean(0).tolist() for i in range(3)]
    dest = root/f"{area}-scores.json"
    require(not dest.exists(), "existing scores")
    write_json(dest, dict(ids=list(indexed(root/"rgb/nutrition-test.jsonl")), vocabulary=meta["vocabulary"],
                          presence=p, mass=m, totals=t, freeze=sha(root/"freeze.json")))


def nutrition(plan, root):
    ids = list(indexed(root/"rgb/nutrition-test.jsonl"))
    sources, signatures = [], []
    for key in ("C", "D", "E", "F", "hybrid"):
        path = root/f"{key}.jsonl"
        done = read(root/f"{key}.done.json")
        require(done["freeze"] == sha(root/"freeze.json") and done["sha256"] == sha(path), "input changed")
        sources.append(indexed(path))
        signatures.append(done["sha256"])
    require(all(set(s) == set(ids) for s in sources) and len(set(signatures)) == 5, "source coverage")
    blocks = [read(root/f"{k}-scores.json") for k in ("features", "large")]
    names = blocks[0]["vocabulary"]
    require(all(b["ids"] == ids and b["freeze"] == sha(root/"freeze.json")
                and b["vocabulary"] == names for b in blocks), "wrong heads")
    mean = {k: torch.tensor([b[k] for b in blocks]).mean(0).tolist() for k in ("presence", "mass", "totals")}
    cfg = dict(kernel_weight=0., **{k: plan["nutrition"][k] for k in ("threshold", "vote_weight", "total_shares")})
    out = []
    for j, key in enumerate(ids):
        choices = fuse(names, mean["presence"][j], mean["mass"][j], mean["totals"][j],
                       mean, j, [s[key] for s in sources], cfg)
        items, totals = next((v, t) for name, v, t in choices if name == "neural_vote")
        record = assemble([dict(name=n, weight_g=g) for n, g in items.items()], [round(totals[0]), *totals[1:]])
        out.append(dict(id=key, record=record, status="ok"))
    require(not (root/"nutrition.jsonl").exists(), "refusing overwrite")
    write_jsonl(root/"nutrition.jsonl", out)
    write_json(root/"nutrition.protocol.json", dict(config=cfg, sources=signatures, samples=len(out),
               sha256=sha(root/"nutrition.jsonl"), freeze=sha(root/"freeze.json")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["caption", "features", "large", "nutrition"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scratch", type=Path, required=True)
    args = p.parse_args()
    root = args.out.absolute()
    plan = load_lock(root)
    if args.stage == "caption":
        caption(plan, root, args.scratch)
    elif args.stage == "nutrition":
        nutrition(plan, root)
    else:
        meal_head(plan, root, args.scratch, args.stage)
