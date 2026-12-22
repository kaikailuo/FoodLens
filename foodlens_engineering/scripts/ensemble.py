"""Fuse prediction files without access to references. Call from foodlens_engineering."""
import argparse
import hashlib
import json
from pathlib import Path

from foodlens.ensemble import fuse_records, rank_caption


def indexed(path):
    result = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["id"]
            if not isinstance(key, str) or not key.strip() or key in result:
                raise ValueError(f"invalid or duplicate id in {path}")
            result[key] = row
    if not result:
        raise ValueError(f"empty source: {path}")
    return result


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def clip_scores(manifest, sources, data_root, model_dir, device):
    import torch
    from torch.nn.functional import normalize
    from PIL import Image
    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast
    from foodlens.data import safe_image_path

    model = CLIPModel.from_pretrained(model_dir, local_files_only=True,
                                      attn_implementation="eager").to(device).eval()
    tokenizer = CLIPTokenizerFast.from_pretrained(model_dir, local_files_only=True)
    processor = CLIPImageProcessor.from_pretrained(model_dir, local_files_only=True)

    def unit(x):
        return normalize((x if torch.is_tensor(x) else x.pooler_output).float(), dim=-1)

    ids = list(manifest)
    for start in range(0, len(ids), 8):
        batch = ids[start:start + 8]
        images, texts = [], []
        for key in batch:
            with Image.open(safe_image_path(data_root, manifest[key]["image"])) as im:
                images.append(im.convert("RGB"))
            texts.extend("A photo depicts " + source[key].get("caption", "") for source in sources)
        with torch.inference_mode():
            pixels = processor(images=images, return_tensors="pt").to(device)
            tokens = tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
            visual = unit(model.get_image_features(**pixels))
            words = unit(model.get_text_features(**tokens)).reshape(len(batch), len(sources), -1)
            scores = (2.5 * (visual[:, None] * words).sum(-1).clamp_min(0)).tolist()
        yield from scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["caption", "nutrition"])
    parser.add_argument("--manifest", type=Path, required=True, help="RGB-only id/image JSONL")
    parser.add_argument("--sources", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new directory")
    parser.add_argument("--votes", type=int, help="fixed vote ablation; default is adaptive consensus")
    parser.add_argument("--clip", type=Path)
    parser.add_argument("--data-root", default="../data")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if len(set(p.resolve() for p in args.sources)) != len(args.sources) or len(args.sources) < 2:
        parser.error("choose at least two distinct sources")
    manifest = indexed(args.manifest)
    if any(set(r) != {"id", "image"} for r in manifest.values()):
        parser.error("only id/image allowed")
    sources = [indexed(path) for path in args.sources]
    if any(s.keys() != manifest.keys() for s in sources):
        parser.error("source IDs must cover exactly the manifest; retain explicit failure rows")
    protocol = {"task": args.task, "manifest_sha256": sha(args.manifest),
                "sources_sha256": [sha(p) for p in args.sources], "samples": len(manifest)}
    if args.task == "caption":
        if not args.clip:
            parser.error("local --clip required")
        protocol.update(clip_sha256={p.name: sha(p) for p in args.clip.iterdir() if p.is_file()},
                        repetition_penalty=0.03)
        scores = clip_scores(manifest, sources, args.data_root, args.clip, args.device)
    else:
        if args.votes is not None and not 1 <= args.votes <= len(sources):
            parser.error("invalid vote count")
        protocol.update(votes=args.votes, strategy="fixed" if args.votes else "adaptive-v1")
        scores = [None] * len(manifest)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "predictions.jsonl").open("x", encoding="utf-8") as f:
        for key, values in zip(manifest, scores, strict=True):
            rows = [s[key] for s in sources]
            result = rank_caption(rows, values) if values is not None else fuse_records(rows, args.votes)
            f.write(json.dumps({"id": key, **result}, ensure_ascii=False, allow_nan=False) + "\n")
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
