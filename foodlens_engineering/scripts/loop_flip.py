"""Deterministic test-time image augmentation on the validation split only."""

import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from foodlens.runtime import write_json, write_jsonl
from scripts.ensemble import sha, indexed
from scripts.rgb_features import SPECS, Views, load_encoder, encode
from scripts.rgb_probe import train_rows, classify
from scripts.rgb_text import class_text


def combine(original, flipped, cropped):
    if original.shape != flipped.shape or cropped.shape != original.shape:
        raise ValueError("view mismatch")
    if original.ndim == 3:
        if original.size(1) != 16:
            raise ValueError("expected a 4x4 spatial grid")
        flipped = flipped.unflatten(1, (4, 4)).flip(2).flatten(1, 2)
    return F.normalize(0.5 * original.float() + 0.30 * flipped.float() + 0.20 * cropped.float(), dim=-1)


@torch.no_grad()
def main(args):
    root = args.out
    args.rgb = args.base / "locked-rgb"
    manifest = args.rgb / "caption-val.jsonl"
    train = list(indexed(args.rgb / "caption-train.jsonl"))
    query = list(indexed(manifest))
    if set(train) & set(query):
        raise ValueError("identity collision")
    root.mkdir(exist_ok=False, parents=True)
    locked = json.loads((args.base / "cap-text/probe/protocol.json").read_text())
    folders = dict(
        clip="clip-vit-base-patch32",
        dinov2="dinov2-large-47b73eef",
        siglip2="siglip2-so400m-patch14-384-e8e48729",
    )
    pairs, hashes = {}, {}
    for k, folder in folders.items():
        start = monotonic()
        model_dir = args.models / folder
        model = load_encoder(k, model_dir, torch.device("cuda"))
        cfg = json.loads((model_dir / "preprocessor_config.json").read_text())
        ds = Views(manifest, args.data, "caption", SPECS[k]["caption"], cfg["resample"])
        path = args.base / "features" / f"{k}-caption-val.pt"
        if sha(path) != locked["features"][path.name]:
            raise ValueError("unexpected cached global features")
        orig = torch.load(path, map_location="cpu", weights_only=True)
        if orig["ids"] != query or orig["protocol"]["manifest_sha256"] != sha(manifest):
            raise ValueError("invalid original cache")
        spatial = k != "clip"
        if spatial:
            grid = torch.load(args.base / "grid" / path.name, map_location="cpu", weights_only=True)
            if grid["ids"] != query or grid["protocol"]["manifest_sha256"] != sha(manifest):
                raise ValueError("invalid grid")
            orig["grid"] = grid["grid"]
        mean = torch.tensor(cfg["image_mean"], device="cuda")
        std = torch.tensor(cfg["image_std"], device="cuda")
        parts = {}
        offset = 0
        for batch in DataLoader(ds, batch_size=16, num_workers=4, pin_memory=True):
            x = ((batch[:, 0].cuda().float() / 255 - mean) / std).permute(0, 3, 1, 2).contiguous()
            margin = round(0.065 * x.shape[-1])
            crop = F.interpolate(
                x[:, :, margin:-margin, margin:-margin],
                size=x.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            z = encode(model, k, torch.cat((x.flip(3), crop)).to(model.dtype), spatial)
            for key, v in z.items():
                a, b = v.cpu().chunk(2)
                merged = combine(orig[key][offset : offset + len(x), 0], a, b)
                parts.setdefault(key, []).append(merged.half()[:, None])
            offset += len(x)
        del model
        torch.cuda.empty_cache()
        tensors = {key: torch.cat(values) for key, values in parts.items()}
        metadata = dict(
            orig["protocol"],
            views=["original", "flip", "central_87pct"],
            mix=[0.50, 0.30, 0.20],
            grid_side=4 if spatial else None,
            seconds=monotonic() - start,
            batch=16,
        )
        with (root / path.name).open("xb") as stream:
            torch.save(dict(ids=query, protocol=metadata, **tensors), stream)
        hashes[path.name] = sha(root / path.name)
        training = path.with_name(f"{k}-caption-train.pt")
        if sha(training) != locked["features"][training.name]:
            raise ValueError("unexpected training features")
        bank = torch.load(training, map_location="cpu", weights_only=True)
        if bank["ids"] != train:
            raise ValueError("train misalignment")
        for field in ("global", "mean"):
            pairs[k, field] = [v[field].float().cuda() for v in [bank, tensors]]
        print(k, offset, round(monotonic() - start, 1), flush=True)
    rows = train_rows(args, "caption", train)
    names = sorted({r["category"] for r in rows})
    cat = {name: j for j, name in enumerate(names)}
    y = torch.tensor([cat[r["category"]] for r in rows], device="cuda")
    scores = classify(pairs, y, len(names))
    prototypes = class_text(args.models / folders["siglip2"], names, "cuda")
    scores["siglip2-text"] = pairs["siglip2", "global"][1][:, 0] @ prototypes.T
    weights = locked["coefficients"]
    if set(scores) != set(weights):
        raise ValueError("different classifier")
    probs, ix = sum(weights[k] * v for k, v in scores.items()).softmax(1).topk(5, 1)
    write_jsonl(
        root / "categories.jsonl",
        (
            dict(id=k, categories=[names[j] for j in idx], confidence=p)
            for k, idx, p in zip(query, ix.tolist(), probs.tolist(), strict=True)
        ),
    )
    write_json(
        root / "protocol.json",
        dict(
            manifest=sha(manifest),
            features=hashes,
            weights=weights,
            training=sha(args.rgb / "training/caption.jsonl"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "models", "data", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    main(parser.parse_args())
