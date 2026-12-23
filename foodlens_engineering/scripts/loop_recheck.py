"""Compare two outputs of the same model without access to validation labels."""

import argparse
import json
from pathlib import Path
import numpy as np
from foodlens.runtime import write_json, write_jsonl
from scripts.ensemble import indexed, sha

MARGIN = 0.02


def run(root, mode):
    bundles = [root / f"{d}-{mode}" for d in ("decoded", "without-hint")]
    protocol = [json.loads((p / "protocol.json").read_text()) for p in bundles]
    if any(protocol[0][key] != protocol[1][key] for key in ("checkpoint", "features", "also", "beams")):
        raise ValueError("decoder changed")
    paths = [p / "beam-0.jsonl" for p in bundles]
    rows = [indexed(p) for p in paths]
    dest = root / ("recheck-" + mode)
    scores = json.loads((dest / "rank/cosine.json").read_text())
    above = json.loads((dest / "rank/protocol.json").read_text())
    values = np.asarray(scores["scores"])
    if (
        above["sources"] != [sha(p) for p in paths]
        or any(list(r) != scores["ids"] for r in rows)
        or values.shape != (len(rows[0]), 2)
        or not np.isfinite(values).all()
    ):
        raise ValueError("unaligned outputs")
    indices = (values[:, 1] > values[:, 0] + MARGIN).astype(int)
    predictions = []
    for key, j in zip(scores["ids"], indices, strict=True):
        row = rows[j][key]
        if row["status"] != "ok" or not row["caption"].strip():
            raise ValueError("incomplete prediction")
        predictions.append({**row, "source_index": int(j)})
    out = dest / "switch.jsonl"
    if out.exists():
        raise FileExistsError(out)
    write_jsonl(out, predictions)
    write_json(
        dest / "protocol.json",
        dict(sources=above["sources"], switched=int(indices.sum()), margin=MARGIN, output=sha(out)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--mode", choices=("ce", "scst"), required=True)
    run(**vars(p.parse_args()))
