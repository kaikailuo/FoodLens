"""Train-only category classification and label-free RGB feature alignment."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from foodlens.data import read_jsonl
from foodlens.rgb import calibrate, local_votes, ridge_logits, stratified_indices
from foodlens.runtime import write_json, write_jsonl
from scripts.ensemble import indexed, sha
from scripts.rgb_features import FILES, SPECS


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--rgb", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--encoders", nargs="+", required=True, choices=SPECS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    return p


def load_rgb(args, task):
    if len(args.encoders) != len(set(args.encoders)):
        raise ValueError("duplicate encoder")
    ids, pairs, hashes = [], {}, {}
    for split in ("train", "val"):
        stem = f"{task}-{split}"
        path = args.rgb/f"{stem}.jsonl"
        rows = indexed(path)
        if any(set(row) != {"id", "image"} for row in rows.values()):
            raise ValueError("only id/image allowed")
        ids.append(list(rows))
        for kind in args.encoders:
            file = args.features/f"{kind}-{stem}.pt"
            block = torch.load(file, map_location="cpu", weights_only=True)
            protocol = block.pop("protocol")
            if (block.pop("ids") != list(rows) or protocol["manifest_sha256"] != sha(path)
                    or protocol["kind"] != kind or protocol["spec"] != SPECS[kind]
                    or protocol["processor_sha256"] != FILES[kind]["preprocessor_config.json"]
                    or protocol["task"] != task):
                raise ValueError(f"mismatched cache {file}")
            hashes[file.name] = sha(file)
            for name, tensor in block.items():
                if len(tensor) != len(rows) or not torch.isfinite(tensor).all():
                    raise ValueError(f"invalid tensor {file}")
                pairs.setdefault((kind, name), []).append(tensor.to(args.device, dtype=torch.float32))
    if set(ids[0]) & set(ids[1]):
        raise ValueError("training and validation overlap")
    return *ids, pairs, hashes


def train_rows(args, task, ids):
    hashes = json.loads((args.rgb/"input_hashes.json").read_text())
    if task == "caption":
        file, digest, key = args.rgb/"training/caption.jsonl", hashes["caption_train"], "id"
    else:
        file, digest, key = args.data/"annotations/train.jsonl", hashes["train"], "dish_id"
    if sha(file) != digest:
        raise ValueError("training data changed")
    rows = [x for x in read_jsonl(file) if x["split"] == "train"]
    if [r[key] for r in rows] != ids:
        raise ValueError("training label alignment mismatch")
    return rows


def classify(pairs, y, classes, fit=None, hold=None):
    outputs = {}
    labels = F.one_hot(y, classes).float()
    for (kind, name), (train, val) in pairs.items():
        if name == "grid":
            continue
        tr = train[:, 0] if fit is None else train[fit, 0]
        query = val[:, 0] if hold is None else train[hold, 0]
        targets = labels if fit is None else labels[fit]
        outputs[f"{kind}-{name}-linear"] = ridge_logits(tr, targets, query)
        if name == "global":
            outputs[f"{kind}-{name}-local"] = local_votes(tr, targets, query)
    return outputs


def main():
    parser = arguments()
    parser.add_argument("--siglip-text", type=Path)
    args = parser.parse_args()
    if args.siglip_text and "siglip2" not in args.encoders:
        parser.error("--siglip-text requires the siglip2 encoder")
    args.out.mkdir(parents=True, exist_ok=False)
    train, query, pairs, hashes = load_rgb(args, "caption")
    rows = train_rows(args, "caption", train)
    names = sorted({x["category"] for x in rows})
    index = {name: i for i, name in enumerate(names)}
    labels = [index[x["category"]] for x in rows]
    y = torch.tensor(labels, device=args.device)
    fit, hold = stratified_indices(labels)
    cv = classify(pairs, y, len(names), fit, hold)
    if args.siglip_text:
        from scripts.rgb_text import class_text
        prototypes = class_text(args.siglip_text, names, args.device)
        cv["siglip2-text"] = pairs["siglip2", "global"][0][hold, 0] @ prototypes.T
    weights = calibrate(list(cv.values()), y[hold])
    cv_scores = sum(w * score for score, w in zip(cv.values(), weights, strict=True))
    protocol = dict(features=hashes, classes=len(names), train=len(train), calibration=len(hold),
                    coefficients=dict(zip(cv, weights.tolist(), strict=True)),
                    calibration_accuracy=float((cv_scores.argmax(1) == y[hold]).float().mean()))
    print(protocol)
    out = classify(pairs, y, len(names))
    if args.siglip_text:
        out["siglip2-text"] = pairs["siglip2", "global"][1][:, 0] @ prototypes.T
        protocol["tokenizer_sha256"] = sha(args.siglip_text/"tokenizer.json")
    scores = sum(w * score for score, w in zip(out.values(), weights, strict=True))
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite category logits")
    probs, indices = scores.softmax(1).topk(5, dim=1)
    write_jsonl(args.out/"categories.jsonl",
                (dict(id=k, categories=[names[j] for j in ix], confidence=pr)
                 for k, ix, pr in zip(query, indices.tolist(), probs.tolist(), strict=True)))
    write_json(args.out/"protocol.json", protocol)


if __name__ == "__main__":
    main()
