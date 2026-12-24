"""Replay trained meal heads from locked RGB features, without any train or validation labels."""
import argparse
import json
from pathlib import Path

import torch

from foodlens.runtime import write_json
from scripts.ensemble import indexed, sha
from scripts.rgb_features import FILES, SPECS
from scripts.rgb_portions import MealHead


@torch.inference_mode()
def apply_head(state, blocks, device):
    kinds, names = state["kinds"], state["vocabulary"]
    features = []
    for field, (center, scale) in zip(("global", "grid"), state["feature_stats"], strict=True):
        x = torch.cat([blocks[k][field] for k in kinds], dim=-1)
        x = ((x-center)/scale).clamp(-8, 8)
        features.append(x.half().float() if field == "grid" and state["half_local"] else x)
    g, local = features
    if (local.shape[2] != state["grid_cells"] or local.shape[:2] != g.shape[:2]
            or (g.shape[-1], local.shape[-1]) != state["dimensions"]):
        raise ValueError("incompatible patch or embedding dimensions")
    head = MealHead(*state["dimensions"], len(names), state["config"], torch.ones(len(names)))
    head.load_state_dict(state["parameters"])
    head.to(device).eval()
    a, b, c = head(g.flatten(0, 1), local.flatten(0, 1))
    mean, std = state["mass_stats"]
    center, scale = state["total_stats"]
    values = (a.sigmoid(), (b*std+mean).clamp_min(.1), (c*scale+center).clamp_min(0))
    return [v.unflatten(0, g.shape[:2]).mean(1) for v in values]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "models", "features", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    rgb = indexed(args.manifest)
    if any(set(row) != {"id", "image"} for row in rgb.values()):
        raise ValueError("only id and RGB image path allowed")
    meta = json.loads((args.models/"protocol.json").read_text())
    blocks, draws = {}, []
    for seed in meta["config"]["seeds"]:
        file = args.models/f"seed-{seed}.pt"
        if sha(file) != meta["checkpoints"][file.name]:
            raise ValueError("weight digest mismatch")
        state = torch.load(file, map_location=args.device, weights_only=True)
        if state["seed"] != seed or state["vocabulary"] != meta["vocabulary"] or state["config"] != meta["config"]:
            raise ValueError("incompatible meal checkpoint")
        for kind in state["kinds"]:
            if kind in blocks:
                continue
            path = args.features/f"{kind}-nutrition-val.pt"
            if sha(path) != meta["features"][path.name]:
                raise ValueError("unexpected cached representations")
            block = torch.load(path, map_location="cpu", weights_only=True)
            protocol = block["protocol"]
            if (block["ids"] != list(rgb) or protocol["manifest_sha256"] != sha(args.manifest)
                    or protocol["spec"] != SPECS[kind] or protocol["task"] != "nutrition"
                    or protocol["processor_sha256"] != FILES[kind]["preprocessor_config.json"]):
                raise ValueError("RGB cache mismatch")
            blocks[kind] = {k: block[k].to(args.device, dtype=torch.float32) for k in ("global", "grid")}
        draws.append(apply_head(state, blocks, args.device))
    p, m, t = [torch.stack([d[i] for d in draws]).mean(0).tolist() for i in range(3)]
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/"protocol.json", meta)
    write_json(args.out/"neural_scores.json", dict(ids=list(rgb), presence=p, mass=m, totals=t))


if __name__ == "__main__":
    main()
