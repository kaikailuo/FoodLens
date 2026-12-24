"""Reuse locked RGB validation images for a paired, local, blind evaluation."""
import argparse
import json
from pathlib import Path

from foodlens.judge import prepare_candidates
from foodlens.runtime import write_jsonl
from scripts.ensemble import indexed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--locked", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pairs", nargs=2, type=Path, action="append", required=True,
                   metavar=("PREDICTIONS", "SCORES"))
    args = p.parse_args()
    subset = indexed(args.locked)
    references = []
    for pred, metrics in args.pairs:
        scores = json.loads(metrics.read_text())["per_sample"]
        if not subset.keys() <= scores.keys() or indexed(pred).keys() != scores.keys():
            raise ValueError("incomplete or incompatible candidate files")
        references.append(scores)
    args.out.mkdir(parents=True, exist_ok=False)
    blind = args.out/"blind"
    candidates = prepare_candidates(args.locked, [x[0] for x in args.pairs], blind)
    private = json.loads((blind/"private_mapping.json").read_text())
    order = {row["candidate_id"]: row["source_index"] for row in private}
    write_jsonl(args.out/"traditional.jsonl",
                (dict(sample_id=c["sample_id"], image_id=c["image_id"],
                      scores=references[order[c["candidate_id"]]][c["image_id"]]) for c in candidates))


if __name__ == "__main__":
    main()
