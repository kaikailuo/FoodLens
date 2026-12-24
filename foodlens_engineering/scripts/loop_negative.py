"""One fixed, reference-free negative control for a blinded caption judge."""

import argparse
import random
from pathlib import Path

from foodlens.judge import prepare_candidates
from foodlens.runtime import write_json, write_jsonl
from scripts.ensemble import indexed, sha


def rotate(ids, seed=42):
    ids = sorted(ids)
    if len(ids) < 2 or len(ids) != len(set(ids)):
        raise ValueError("expected distinct IDs")
    random.Random(seed).shuffle(ids)
    return dict(zip(ids, ids[1:] + ids[:1], strict=True))


def prepare(locked, predictions, out):
    images = indexed(locked)
    predicted = indexed(predictions)
    if (
        len(images) != 60
        or not images.keys() <= predicted.keys()
        or any(set(r) != {"id", "image"} for r in images.values())
    ):
        raise ValueError("expected the complete blind validation population")
    if any(predicted[k].get("status") != "ok" or not predicted[k]["caption"].strip() for k in images):
        raise ValueError("negative control requires all real captions present")
    assignment = rotate(images)
    out.mkdir(parents=True, exist_ok=False)
    control = out / "shuffled.jsonl"
    write_jsonl(
        control, (dict(id=k, caption=predicted[assignment[k]]["caption"], status="ok") for k in images)
    )
    prepare_candidates(locked, [predictions, control], out / "blind", seed=42)
    write_json(
        out / "assignment.json",
        dict(
            seed=42,
            locked=sha(locked),
            source=sha(predictions),
            mapping=assignment,
            description="Negative control only. The same 60 captions are assigned to different images.",
        ),
    )
    print("Locked 60 matched and 60 shuffled pairs", sha(out / "blind/candidates.jsonl"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("locked", "predictions", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args()
    prepare(args.locked, args.predictions, args.out)
