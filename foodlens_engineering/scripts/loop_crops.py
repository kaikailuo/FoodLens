"""Frozen SigLIP2 views of the full plate and overlapping regions, from RGB only."""

import argparse
import json
from pathlib import Path
from time import monotonic
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from foodlens.data import safe_image_path
from foodlens.runtime import write_json
from scripts.ensemble import sha
from scripts.rgb_features import Views, load_encoder, SPECS, encode
from scripts.rgb_probe import train_rows
from scripts.rgb_nutrition import targets
from scripts.rgb_text import embed


BOXES = [
    (0.18, 0, 1, 1),
    (0.27, 0.10, 0.94, 0.94),
    (0.20, 0.04, 0.68, 0.64),
    (0.51, 0.04, 0.99, 0.64),
    (0.20, 0.40, 0.68, 1),
    (0.51, 0.40, 0.99, 1),
]


class Crops(Views):
    def __getitem__(self, idx):
        with Image.open(safe_image_path(self.data, self.rows[idx]["image"])) as im:
            rgb = im.convert("RGB")
            sizes = rgb.size * 2
            parts = []
            for bounds in BOXES:
                box = tuple(round(dim * value) for dim, value in zip(sizes, bounds, strict=True))
                parts.append(np.asarray(rgb.crop(box).resize((self.side, self.side), self.resample)))
            return torch.from_numpy(np.stack(parts))


@torch.inference_mode()
def run(args):
    args.out.mkdir(exist_ok=False, parents=True)
    cfg = json.loads((args.model / "preprocessor_config.json").read_text())
    ds = {
        s: Crops(args.rgb / f"nutrition-{s}.jsonl", args.data, "nutrition", 384, cfg["resample"])
        for s in ("train", "val")
    }
    keys = {s: [r["id"] for r in ds[s].rows] for s in ds}
    if set(keys["train"]) & set(keys["val"]):
        raise ValueError("overlap")
    names, _ = targets(train_rows(args, "nutrition", keys["train"]), "cpu")
    templates = ("a photo of {}", "a serving of {}", "a plate of food with {}", "a closeup of {}", "{}")
    text = embed(args.model, [phrase.format(n) for n in names for phrase in templates], "cuda")
    text = F.normalize(text.reshape(len(names), len(templates), -1).mean(1))
    torch.cuda.empty_cache()
    model = load_encoder("siglip2", args.model, torch.device("cuda"))
    mean = torch.tensor(cfg["image_mean"], device="cuda")
    std = torch.tensor(cfg["image_std"], device="cuda")
    for split in ("train", "val"):
        features = []
        start = monotonic()
        loader = DataLoader(ds[split], batch_size=8, pin_memory=True, num_workers=4)
        for step, batch in enumerate(loader):
            p = batch.flatten(0, 1).cuda(non_blocking=True)
            p = ((p.float() / 255 - mean) / std).permute(0, 3, 1, 2).contiguous()
            global_vec = encode(model, "siglip2", p.to(model.dtype), False)["global"]
            features.append(global_vec.unflatten(0, batch.shape[:2]).cpu())
            if step % 50 == 0:
                print(split, step, len(loader), round(monotonic() - start, 2), flush=True)
        z = torch.cat(features)
        path = args.out / f"{split}.pt"
        if not torch.isfinite(z).all():
            raise ValueError("nonfinite features")
        with path.open("xb") as stream:
            torch.save(
                dict(ids=keys[split], features=z.half(), similarity=z @ text.cpu().T, names=names),
                stream,
            )
        write_json(
            args.out / f"{split}.json",
            dict(
                boxes=BOXES,
                source=sha(args.rgb / f"nutrition-{split}.jsonl"),
                model=SPECS["siglip2"],
                templates=templates,
                file_sha256=sha(path),
                samples=len(z),
                seconds=monotonic() - start,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("rgb", "data", "model", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())
