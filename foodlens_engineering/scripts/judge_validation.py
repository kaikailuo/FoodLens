"""Prepare a blind A/B/SCST validation comparison, including traditional scores."""
import argparse
import json
from pathlib import Path

from foodlens.judge import lock_samples, prepare_candidates, export_human
from foodlens.runtime import write_jsonl
from scripts.ensemble import indexed


def prepare(archive, out, count):
    a = archive/"scst-eta-screen-v2"
    b = archive/"b-scst-screen-v1"
    r = archive/"scst-reward-screen-v1/cider-entity"
    subset = indexed(b/"validation_subset.jsonl")
    if any(row["split"] != "val" for row in subset.values()):
        raise ValueError("expected validation data only")
    files = [(p/"baseline_predictions.jsonl", p/"baseline_metrics.json") for p in (a, b)]
    files.append((r/"predictions-100.jsonl", r/"metrics-100.json"))
    predictions = [indexed(path) for path, _ in files]
    scores = [json.loads(path.read_text(encoding="utf-8"))["text"]["per_sample"] for _, path in files]
    if any(p.keys() != subset.keys() for p in predictions + scores):
        raise ValueError("unaligned candidate populations")
    out.mkdir(parents=True, exist_ok=False)
    write_jsonl(out/"rgb.jsonl", ({"id": i, "image": row["image"]} for i, row in subset.items()))
    lock_samples(out/"rgb.jsonl", out/"locked.jsonl", count=count)
    blind = out/"blind"
    candidates = prepare_candidates(out/"locked.jsonl", [p for p, _ in files], blind)
    mapping = json.loads((blind/"private_mapping.json").read_text(encoding="utf-8"))
    source = {r["candidate_id"]: r["source_index"] for r in mapping}
    # Neither model identity nor reference-based scores enter the Judge prompt.
    write_jsonl(out/"traditional.jsonl", (
        {"sample_id": c["sample_id"], "image_id": c["image_id"],
         "scores": scores[source[c["candidate_id"]]][c["image_id"]]} for c in candidates))
    for rater in ("R1", "R2"):
        export_human(blind/"candidates.jsonl", out/f"{rater}.csv", rater=rater)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=60)
    args = parser.parse_args()
    prepare(args.archive, args.out, args.count)
