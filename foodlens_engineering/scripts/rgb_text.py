"""Image/text agreement from the same frozen local SigLIP2 checkpoint."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from foodlens.ensemble import rank_caption
from foodlens.runtime import write_json, write_jsonl
from foodlens.text import tokenize
from scripts.ensemble import indexed, sha
from scripts.rgb_features import SPECS, load_encoder


@torch.no_grad()
def embed(path, texts, device):
    from transformers import AutoTokenizer
    model = load_encoder("siglip2", path, torch.device(device))
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    vectors = []
    for i in range(0, len(texts), 96):
        tokens = tokenizer([t.lower() for t in texts[i:i+96]], padding="max_length",
                           truncation=True, max_length=64, return_tensors="pt")
        vectors.append(F.normalize(model.get_text_features(input_ids=tokens.input_ids.to(device)).float()))
    return torch.cat(vectors)


def class_text(path, names, device):
    templates = ["a photo of {}.", "a serving of {}.", "{}"]
    prompts = [s.format(name.replace("_", " ")) for name in names for s in templates]
    z = embed(path, prompts, device)
    return F.normalize(z.reshape(len(names), len(templates), -1).mean(1))


def contains(text, category):
    words = tokenize(text)
    name = tokenize(category.replace("_", " "))
    return any(words[j:j+len(name)] == name for j in range(len(words)-len(name)+1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "manifest", "features", "categories", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--sources", type=Path, nargs="+", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--split", choices=["val", "test"], default="val")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    images = indexed(args.manifest)
    cats = indexed(args.categories)
    sources = [indexed(s) for s in args.sources]
    if (any(set(row) != {"id", "image"} for row in images.values()) or
            any(r.keys() != images.keys() for r in [cats, *sources])):
        raise ValueError("unaligned predictions or invalid RGB input")
    cache = torch.load(args.features/f"siglip2-caption-{args.split}.pt", map_location="cpu", weights_only=True)
    if (cache["ids"] != list(images) or cache["protocol"]["manifest_sha256"] != sha(args.manifest)
            or cache["protocol"]["spec"] != SPECS["siglip2"]):
        raise ValueError("image features not aligned")
    text = [s[key].get("caption", "") for key in images for s in sources]
    unique = list(dict.fromkeys(text))
    lookup = {v: j for j, v in enumerate(unique)}
    words = embed(args.model, unique, args.device)[[lookup[t] for t in text]].view(len(images), len(sources), -1)
    visual = F.normalize(cache["global"][:, 0].to(args.device).float())
    scores = (visual[:, None]*words).sum(-1).cpu()
    write_json(args.out/"cosine.json", dict(ids=list(images), scores=scores.tolist()))
    variants = [("similarity", 0.)]
    if args.split == "val":
        variants.append(("category", .025))
    for name, bonus in variants:
        results = []
        for key, values in zip(images, scores.tolist(), strict=True):
            cat = cats[key]
            rows = [s[key] for s in sources]
            for i, row in enumerate(rows):
                if contains(row.get("caption", ""), cat["categories"][0]):
                    values[i] += bonus*cat["confidence"][0]
                if row.get("truncated"):
                    values[i] -= .05
            results.append(dict(id=key, **rank_caption(rows, values, penalty=.02)))
        write_jsonl(args.out/f"{name}.jsonl", results)
    write_json(args.out/"protocol.json", dict(sources=[sha(s) for s in args.sources],
               tokenizer_sha256=sha(args.model/"tokenizer.json"), categories=sha(args.categories),
               manifest=sha(args.manifest), samples=len(images), unique_texts=len(unique)))


if __name__ == "__main__":
    main()
