"""Extract frozen, local image representations. Training and inference share RGB-only input."""
import argparse
import json
import math
from pathlib import Path
import time

from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from foodlens.data import read_jsonl, safe_image_path, audit_caption_rows
from foodlens.runtime import write_json, write_jsonl
from scripts.ensemble import sha

CONFIG = Path(__file__).resolve().parents[1]/"configs/rgb"
SPECS = json.loads((CONFIG/"encoders.json").read_text())
FILES = json.loads((CONFIG/"files.json").read_text())


def prepare(data, out):
    manifest = data/"caption_manifest.jsonl"
    locked = json.loads((data/"sources.json").read_text())
    if sha(manifest) != locked["food500_manifest"]["sha256"]:
        raise ValueError("Food500 manifest does not match its lock")
    cap = read_jsonl(manifest)
    audit_caption_rows(cap)
    out.mkdir(parents=True, exist_ok=False)
    # Only this audit step reads the full caption manifest. Subsequent fitting
    # reads the materialized training partition. No labels enter a query row.
    labels = out/"training"/"caption.jsonl"
    write_jsonl(labels, ({k: x[k] for k in ("id", "split", "caption", "category")}
                         for x in cap if x["split"] == "train"))
    provenance = {"caption": sha(manifest), "caption_train": sha(labels)}
    for split in ("train", "val"):
        rows = [{"id": x["id"], "image": x["image"]} for x in cap if x["split"] == split]
        write_jsonl(out/f"caption-{split}.jsonl", rows)
        ann = data/"annotations"/f"{split}.jsonl"
        expected = next(x for x in locked["nutrition"]["splits"] if x["path"] == f"annotations/{split}.jsonl")
        if sha(ann) != expected["sha256"]:
            raise ValueError("Nutrition data does not match its lock")
        rows = read_jsonl(ann)
        if any(row["split"] != split for row in rows):
            raise ValueError("Nutrition split mismatch")
        provenance[split] = sha(ann)
        write_jsonl(out/f"nutrition-{split}.jsonl", ({"id": x["dish_id"], "image": x["image"]} for x in rows))
    for task in ("caption", "nutrition"):
        train, val = [set(x["id"] for x in read_jsonl(out/f"{task}-{k}.jsonl")) for k in ("train", "val")]
        if train & val:
            raise ValueError("overlapping splits")
    write_json(out/"input_hashes.json", provenance)


class Views(Dataset):
    def __init__(self, path, data, task, side, resample):
        self.rows = read_jsonl(path)
        if not self.rows or any(set(x) != {"id", "image"} for x in self.rows):
            raise ValueError("only id/image allowed")
        if len({x["id"] for x in self.rows}) != len(self.rows):
            raise ValueError("duplicate image IDs")
        self.data, self.task, self.side, self.resample = data, task, side, resample

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        with Image.open(safe_image_path(self.data, row["image"])) as im:
            im = im.convert("RGB")
            w, h = im.size
            views = [im]
            if self.task == "nutrition":
                # Overhead training images have a frame and scale on the left margin.
                views.append(im.crop((round(.20*w), 0, w, round(.95*h))))
            return torch.from_numpy(np.stack([np.asarray(v.resize((self.side, self.side), self.resample))
                                              for v in views]))


def load_encoder(kind, path, device):
    from transformers import CLIPModel, Dinov2Model, SiglipModel
    spec = SPECS[kind]
    if any(sha(path/name) != expected for name, expected in FILES[kind].items()):
        raise ValueError("unexpected processor or architecture files")
    if sha(path/spec["file"]) != spec["sha256"]:
        raise ValueError("unexpected visual weights")
    cls = {"clip": CLIPModel, "dinov2": Dinov2Model, "siglip2": SiglipModel}[kind]
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    return cls.from_pretrained(path, local_files_only=True, dtype=dtype,
                               attn_implementation="sdpa").to(device).eval()


def encode(model, kind, pixels, spatial, grid_side=4):
    if kind == "dinov2":
        z = model(pixel_values=pixels)
        global_vec, patches = z.last_hidden_state[:, 0], z.last_hidden_state[:, 1:]
    else:
        z = model.vision_model(pixel_values=pixels)
        if kind == "clip":
            global_vec, patches = model.visual_projection(z.pooler_output), z.last_hidden_state[:, 1:]
        else:
            global_vec, patches = z.pooler_output, z.last_hidden_state
    features = {"global": global_vec, "mean": patches.float().mean(1)}
    if spatial:
        b, count, channels = patches.shape
        s = math.isqrt(count)
        grid = patches.transpose(1, 2).reshape(b, channels, s, s)
        features["grid"] = F.adaptive_avg_pool2d(grid.float(), (grid_side, grid_side)).flatten(2).transpose(1, 2)
    return {k: F.normalize(v.float(), dim=-1) for k, v in features.items()}


@torch.inference_mode()
def extract(model, kind, model_dir, manifest, data, task, destination, batch, device, caption_grid=False, grid_side=4):
    cfg = json.loads((model_dir/"preprocessor_config.json").read_text())
    side = SPECS[kind][task]
    ds = Views(manifest, data, task, side, cfg["resample"])
    mean = torch.tensor(cfg["image_mean"], device=device)
    std = torch.tensor(cfg["image_std"], device=device)
    loader = DataLoader(ds, batch_size=batch, num_workers=6, pin_memory=device.type == "cuda")
    blocks = {}
    t = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for j, images in enumerate(loader):
        b, views = images.shape[:2]
        pixels = images.flatten(0, 1).to(device, non_blocking=True)
        pixels = ((pixels.float()/255 - mean)/std).permute(0, 3, 1, 2).contiguous()
        feats = encode(model, kind, pixels.to(model.dtype), task == "nutrition" or caption_grid, grid_side)
        for key, tensor in feats.items():
            blocks.setdefault(key, []).append(tensor.unflatten(0, (b, views)).cpu().half())
        if j % 50 == 0:
            print(kind, manifest.stem, j, len(loader), round(time.monotonic()-t, 1), flush=True)
    tensors = {k: torch.cat(parts) for k, parts in blocks.items()}
    if not all(torch.isfinite(v).all() for v in tensors.values()):
        raise ValueError("nonfinite embedding")
    elapsed = time.monotonic()-t
    protocol = dict(kind=kind, task=task, manifest_sha256=sha(manifest), spec=SPECS[kind],
                    dtype=str(model.dtype), grid_side=grid_side if "grid" in tensors else None, batch=batch, samples=len(ds), seconds=elapsed,
                    images_per_second=len(ds)/elapsed, processor_sha256=sha(model_dir/"preprocessor_config.json"),
                    peak_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None)
    with destination.open("xb") as f:
        torch.save(dict(ids=[z["id"] for z in ds.rows], protocol=protocol, **tensors), f)
    write_json(destination.with_suffix(".json"), protocol)
    print("done", destination.name, round(elapsed, 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--caption-grid", action="store_true")
    parser.add_argument("--kind", choices=SPECS)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--task", choices=("nutrition", "caption", "both"), default="both")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--grid-side", type=int, choices=(4, 8), default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.data, args.rgb)
        return
    if not args.kind or not args.model or not args.out:
        parser.error("--kind, --model and --out are required for extraction")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = load_encoder(args.kind, args.model, device)
    for task in (["nutrition", "caption"] if args.task == "both" else [args.task]):
        for split in ("train", "val"):
            stem = f"{task}-{split}"
            extract(model, args.kind, args.model, args.rgb/(stem+".jsonl"), args.data, task,
                    args.out/f"{args.kind}-{stem}.pt", args.batch, device, args.caption_grid, args.grid_side)


if __name__ == "__main__":
    main()
