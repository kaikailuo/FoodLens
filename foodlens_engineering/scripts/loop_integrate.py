"""Integrate the meal list and whole-plate regressions with a fixed validation recipe."""

import argparse
import json
from pathlib import Path
import numpy as np

from scripts.loop_records import mix, output
from scripts.ensemble import indexed, sha
from foodlens.runtime import write_jsonl, write_json


def read(path):
    return json.loads(path.read_text())


def inputs(base, new, prior):
    files = [
        *(prior / "nutrition" / f"{letter}.jsonl" for letter in "CDEF"),
        prior / "visual/hybrid/best_validation_predictions.jsonl",
    ]
    sources = [indexed(p) for p in files]
    manifest = base / "locked-rgb/nutrition-val.jsonl"
    images = indexed(manifest)
    if any(set(row) != {"id", "image"} for row in images.values()) or any(
        s.keys() != images.keys() for s in sources
    ):
        raise ValueError("invalid visual inputs")
    keys = list(images)
    signatures = [sha(p) for p in files]
    if signatures != read(base / "nut-multi/protocol.json")["sources"]:
        raise ValueError("previous predictions changed")
    hashes = {"manifest": sha(manifest), "sources": signatures}

    def load(folder, filename):
        meta = read(folder / "protocol.json")
        if meta["vocabulary"] != vocabulary:
            raise ValueError("mismatched terms")
        path = folder / filename
        hashes[folder.name] = sha(path)
        data = read(path)
        if data.pop("ids") != keys:
            raise ValueError("mismatched image keys")
        values = {k: np.asarray(v) for k, v in data.items()}
        if any(len(w) != len(keys) or not np.isfinite(w).all() for w in values.values()):
            raise ValueError("incomplete model output")
        return values

    vocabulary = read(base / "nut-neural/protocol.json")["vocabulary"]
    blocks = [
        load(f, "neural_scores.json")
        for f in (base / "nut-neural", base / "nut-large", new / "meal-original", new / "meal-extra")
    ]
    quantity = load(new / "quant-difference", "quantities.json")
    aux = {"quantity": quantity["presence"]}
    for name in ("standard", "local"):
        aux[name] = load(new / ("ing-" + name), "presence.json")["presence"]
    aux["consensus"] = (aux["standard"] + aux["local"] + aux["quantity"]) / 3
    return vocabulary, keys, sources, blocks, quantity, aux, hashes


def main(args):
    recipe = read(args.config)
    names, keys, sources, blocks, quantity, aux, hashes = inputs(args.base, args.new, args.previous)
    original = mix(blocks, [0.5, 0.5, 0.0, 0.0])
    main = mix(blocks, [0.15, 0.15, 0.30, 0.40])
    args.out.mkdir(exist_ok=False, parents=True)
    for name, cfg in recipe.items():
        group = dict(main)
        group["totals"] = 0.35 * original["totals"] + 0.65 * quantity["totals"]
        weight = cfg["aux_weight"]
        if weight:
            group["presence"] = (1 - weight) * main["presence"] + weight * aux[cfg["aux"]]
        if "minimum" in cfg:
            group["count"] = 0.5 * main["count"] + 0.5 * quantity["count"]
        policy = {"threshold": cfg["threshold"], "minimum": cfg.get("minimum", 0.75)}
        data = output(names, group, keys, sources, policy)
        write_jsonl(args.out / f"{name}.jsonl", data)
    write_json(
        args.out / "protocol.json",
        dict(
            inputs=hashes,
            recipe=recipe,
            n=len(keys),
            total_weights=[0.35, 0.65],
            head_weights=[0.15, 0.15, 0.30, 0.40],
            outputs={p.name: sha(p) for p in args.out.glob("*.jsonl")},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "new", "previous", "config", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    main(p.parse_args())
