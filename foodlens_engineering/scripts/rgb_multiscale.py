"""Combine two trained portion heads on matching images without reference annotations."""
import argparse
import json
from pathlib import Path

import torch

from foodlens.runtime import write_json, write_jsonl
from foodlens.schema import assemble
from scripts.ensemble import indexed, sha
from scripts.rgb_portions import fuse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = indexed(args.manifest)
    sources = [indexed(p) for p in args.sources]
    sig = [sha(p) for p in args.sources]
    if (any(set(x) != {"id", "image"} for x in manifest.values()) or
            any(x.keys() != manifest.keys() for x in sources) or len(set(sig)) != len(sig)):
        raise ValueError("expected unique image-only predictors covering all IDs")
    blocks, models, names = [], [], None
    for path in args.models:
        meta = json.loads((path/"protocol.json").read_text())
        block = json.loads((path/"neural_scores.json").read_text())
        if names is None:
            names = meta["vocabulary"]
        if names != meta["vocabulary"] or meta["sources"] != sig or block["ids"] != list(manifest):
            raise ValueError("unaligned model inputs")
        blocks.append(block)
        models.append(sha(path/"neural_scores.json"))
    if len(set(models)) != len(models) or len(models) < 2:
        raise ValueError("at least two distinct models required")
    mean = {key: torch.tensor([b[key] for b in blocks]).mean(0).tolist()
            for key in ("presence", "mass", "totals")}
    # The blend uses averaged neural predictions, without a separate kernel branch.
    config = {"total_shares": [1.0]*5, "kernel_weight": 0., "vote_weight": .12, "threshold": .32}
    args.out.mkdir(parents=True, exist_ok=False)
    for mode, params in (("multiscale", config), ("inclusive", dict(config, threshold=.25)),
                         ("conservative", dict(config, threshold=.38))):
        output = []
        for j, key in enumerate(manifest):
            choices = fuse(names, mean["presence"][j], mean["mass"][j], mean["totals"][j],
                           mean, j, [s[key] for s in sources], params)
            items, totals = next((v, t) for name, v, t in choices if name == "neural_vote")
            record = assemble([dict(name=n, weight_g=g) for n, g in items.items()], [round(totals[0]), *totals[1:]])
            output.append(dict(id=key, record=record, status="ok"))
        write_jsonl(args.out/f"{mode}.jsonl", output)
    write_json(args.out/"protocol.json", dict(config=config, models=models, sources=sig,
               thresholds=[.32, .25, .38], manifest=sha(args.manifest), samples=len(manifest)))


if __name__ == "__main__":
    main()
