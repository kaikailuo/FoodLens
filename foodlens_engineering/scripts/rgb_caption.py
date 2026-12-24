"""Use a training-derived opening for an RGB-predicted class, then decode with A or B."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from foodlens.data import RGBManifestDataset, read_jsonl
from foodlens.runtime import write_json
from foodlens.text import tokenize
from foodlens.training import caption_prediction, restore_model
from scripts.ensemble import indexed, sha


OPENINGS = {"", "a", "an", "the", "some", "a plate of", "a bowl of", "a piece of",
            "a serving of", "a glass of", "a pot of", "a slice of", "a portion of",
            "a dish of", "a cup of", "a stack of", "a pile of"}


def openings(rows, index):
    counts = defaultdict(Counter)
    for row in rows:
        if row["split"] != "train":
            continue
        words = tokenize(row["caption"])
        category = row["category"]
        name = tokenize(category.replace("_", " "))
        for j in range(4):
            if " ".join(words[:j]) in OPENINGS and words[j:j+len(name)] == name:
                counts[category][tuple(words[:j+len(name)])] += 1
                break
    result = {}
    for category, stems in counts.items():
        best = min(stems, key=lambda s: (-stems[s], len(s), s))
        seq = [index.get(word, 3) for word in best]
        if 0 < len(seq) <= 10 and min(seq) > 3:
            result[category] = seq
    return result


def decode(model, family, images, prompts, max_tokens=64):
    device = images.device
    if family == "b":
        memory, _ = model.memory(images, with_pooled=True)
    else:
        _, _, memory = model.visual(images)
    n = len(images)
    hard = torch.zeros((n, max_tokens), dtype=torch.long)
    for j, stem in enumerate(prompts):
        if stem:
            hard[j, :len(stem)] = torch.tensor(stem)
    hard = hard.to(device)
    seq = torch.ones((n, 1), dtype=torch.long, device=device)
    done = torch.zeros(n, dtype=torch.bool, device=device)
    cache = None
    finite = torch.tensor(True, device=device)
    for i in range(max_tokens):
        if family == "b":
            logits, cache = model.decode_step(seq[:, -1:], memory, cache)
        else:
            logits, _, cache = model.decode(seq[:, -1:], memory, cache)
        scores = logits[:, -1].clone()
        finite &= torch.isfinite(scores).all()
        scores[:, :2] = -torch.inf
        if i >= 3:
            match = (seq[:, :-2] == seq[:, [-2]]) & (seq[:, 1:-1] == seq[:, [-1]])
            ii, jj = match.nonzero(as_tuple=True)
            scores[ii, seq[ii, jj+2]] = -torch.inf
        token = torch.where(hard[:, i].ne(0), hard[:, i], scores.argmax(1))
        token.masked_fill_(done, 0)
        seq = torch.cat((seq, token[:, None]), dim=1)
        done |= token.eq(2)
        if done.all():
            break
    if not finite:
        raise ValueError("nonfinite logits")
    return seq.tolist()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--categories", type=Path, required=True)
    p.add_argument("--visual", type=Path, required=True, help="directory with a/b best.pt files")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threshold", type=float, default=.30)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if not 0 <= args.threshold <= 1:
        p.error("invalid confidence threshold")
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = indexed(args.manifest)
    pred = indexed(args.categories)
    if pred.keys() != manifest.keys() or any(set(x) != {"id", "image"} for x in manifest.values()):
        raise ValueError("RGB manifest and categories must be aligned")
    if any(set(x) != {"id", "categories", "confidence"} for x in pred.values()):
        raise ValueError("unexpected classifier fields")
    path = args.manifest.parent/"training/caption.jsonl"
    hashes = json.loads((args.manifest.parent/"input_hashes.json").read_text())
    if sha(path) != hashes["caption_train"]:
        raise ValueError("training text mismatch")
    digest = hashes["caption"]
    rows = [r for r in read_jsonl(path) if r["split"] == "train"]
    if set(r["id"] for r in rows) & manifest.keys():
        raise ValueError("training and inference overlap")
    data = RGBManifestDataset(args.manifest, args.data)
    for family in ("b", "a"):
        weight = args.visual/family/"best.pt"
        model, vocab, checkpoint = restore_model(weight, args.device)
        model.eval()
        if checkpoint["metadata"]["input_hashes"]["manifest"] != digest:
            raise ValueError("source manifest mismatch")
        prompt_map = openings(rows, vocab.index)
        count = 0
        with (args.out/f"{family}.jsonl").open("x", encoding="utf8") as f:
            for batch in DataLoader(data, batch_size=80, shuffle=False, num_workers=4):
                batch_pred = [pred[k] for k in batch["id"]]
                stems = [prompt_map.get(x["categories"][0], [])
                         if x["confidence"][0] >= args.threshold else [] for x in batch_pred]
                seq = decode(model, family, batch["image"].to(args.device), stems)
                for key, tokens, stem in zip(batch["id"], seq, stems, strict=True):
                    count += bool(stem)
                    row = dict(id=key, guided=bool(stem), **caption_prediction(tokens, vocab))
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        protocol = dict(guided=count, n=len(manifest), classes_with_stem=len(prompt_map),
                        train_sha256=digest, checkpoint_sha256=sha(weight), threshold=args.threshold,
                        categories_sha256=sha(args.categories), manifest_sha256=sha(args.manifest))
        print(family, protocol)
        write_json(args.out/f"{family}-protocol.json", protocol)


if __name__ == "__main__":
    main()
