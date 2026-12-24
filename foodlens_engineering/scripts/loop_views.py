"""Two extra, deterministic views of an RGB training or validation meal. No labels."""

import argparse
import json
from pathlib import Path
import time

from PIL import Image, ImageOps
import numpy as np
import torch
from torch.utils.data import DataLoader

from foodlens.data import safe_image_path
from foodlens.runtime import write_json
from scripts.ensemble import sha
from scripts.rgb_features import FILES, SPECS, Views, encode, load_encoder

VIEWS = ["flip_centered_plate", "rot90_plate_detail"]


class PlateViews(Views):
    def __getitem__(self, idx):
        row = self.rows[idx]
        with Image.open(safe_image_path(self.data, row["image"])) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size

            def crop(bounds):
                return rgb.crop(tuple(round(v * size) for v, size in zip(bounds, (w, h, w, h))))

            views = [
                ImageOps.mirror(crop((0.18, 0.0, 1.0, 1.0))),
                crop((0.27, 0.10, 0.94, 0.94)).transpose(Image.Transpose.ROTATE_90),
            ]
            return torch.from_numpy(
                np.stack([np.asarray(v.resize((self.side, self.side), self.resample)) for v in views])
            )


@torch.inference_mode()
def main(args):
    k = args.kind
    cfg = json.loads((args.model / "preprocessor_config.json").read_text())
    model = load_encoder(k, args.model, torch.device("cuda"))
    args.out.mkdir(exist_ok=True, parents=True)
    mean = torch.tensor(cfg["image_mean"], device="cuda")
    std = torch.tensor(cfg["image_std"], device="cuda")
    splits = ("test",) if getattr(args, "test_only", False) else ("train", "val")
    for split in splits:
        source = args.rgb / f"nutrition-{split}.jsonl"
        target = args.out / f"{k}-nutrition-{split}.pt"
        if target.exists():
            raise ValueError("refusing to overwrite features")
        ds = PlateViews(source, args.data, "nutrition", SPECS[k]["nutrition"], cfg["resample"])
        batches = DataLoader(ds, batch_size=args.batch, num_workers=4, pin_memory=True)
        blocks = {}
        start = time.monotonic()
        for i, batch in enumerate(batches):
            dims = batch.shape[:2]
            p = batch.flatten(0, 1).cuda(non_blocking=True)
            p = ((p.float() / 255 - mean) / std).permute(0, 3, 1, 2).contiguous()
            for name, z in encode(model, k, p.to(model.dtype), True, 8).items():
                blocks.setdefault(name, []).append(z.unflatten(0, dims).cpu().half())
            if i % 25 == 0:
                print(k, split, i, len(batches), round(time.monotonic() - start, 1), flush=True)
        protocol = dict(
            kind=k,
            task="nutrition",
            manifest_sha256=sha(source),
            spec=SPECS[k],
            processor_sha256=FILES[k]["preprocessor_config.json"],
            grid_side=8,
            views=VIEWS,
            batch=args.batch,
            samples=len(ds),
            seconds=time.monotonic() - start,
        )
        tensors = {key: torch.cat(rows) for key, rows in blocks.items()}
        if not all(torch.isfinite(v).all() for v in tensors.values()):
            raise ValueError("nonfinite views")
        with target.open("xb") as stream:
            torch.save(dict(ids=[r["id"] for r in ds.rows], protocol=protocol, **tensors), stream)
        write_json(target.with_suffix(".json"), dict(**protocol, sha256=sha(target)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "data", "rgb", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--kind", choices=["siglip2", "dinov2"], required=True)
    p.add_argument("--batch", type=int, default=16)
    main(p.parse_args())
