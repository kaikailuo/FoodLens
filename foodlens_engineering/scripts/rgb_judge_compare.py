"""Compare two blinded Judge runs on the same locked images, keyed by run and image."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from foodlens.data import read_jsonl
from foodlens.judge import DIMENSIONS
from foodlens.runtime import write_json
from scripts.ensemble import sha
from scripts.rgb_compare import samples, score_delta


def read_run(directory):
    root = directory/"blind"
    candidates = read_jsonl(root/"candidates.jsonl")
    protocol = json.loads((root/"protocol.json").read_text())
    judge = json.loads((directory/"scores.jsonl.protocol.json").read_text())
    if not (judge["candidates_sha256"] == protocol["candidates_sha256"] == sha(root/"candidates.jsonl")):
        raise ValueError("judge candidate set changed")
    mapping = json.loads((root/"private_mapping.json").read_text())
    scores = read_jsonl(directory/"scores.jsonl")
    index = {r["sample_id"]: r for r in scores}
    if len(index) != len(scores) or set(index) != {r["sample_id"] for r in candidates}:
        raise ValueError("missing or duplicate Judge records")
    groups = []
    for item in sorted(mapping, key=lambda x: x["source_index"]):
        rows = [r for r in candidates if r["candidate_id"] == item["candidate_id"]]
        by_id = {}
        for row in rows:
            result = index[row["sample_id"]]
            if (row["image_id"] in by_id or row["image_id"] != result["image_id"]
                    or row["candidate_id"] != result["candidate_id"]):
                raise ValueError("ambiguous blind mapping")
            by_id[row["image_id"]] = result
        groups.append(by_id)
    return (protocol["locked_manifest_sha256"], judge["backend"], judge["rubric"]), groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "final", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a fresh output")
    lock, runs = read_run(args.control)
    other, final = read_run(args.final)
    if other != lock or len(runs) != 3 or len(final) != 1:
        raise ValueError("expected same locked images, backend and rubric for all candidates")
    groups = dict(zip(("previous", "ce", "scst", "combined"), runs+final, strict=True))
    ids = sorted(runs[0])
    if any(set(g) != set(ids) for g in groups.values()):
        raise ValueError("candidate image sets differ")
    result = dict(images=len(ids), locked_manifest_sha256=lock[0], coverage={}, means={}, paired={})
    for key, group in groups.items():
        result["coverage"][key] = dict(Counter(v["status"] for v in group.values()))
        good = [row for row in group.values() if row["status"] == "ok"]
        result["means"][key] = {dim: float(np.mean([r["scores"][dim]["score"] for r in good]))
                                 if good else None for dim in DIMENSIONS}
    for x, y in (("previous", "combined"), ("ce", "scst")):
        pairs = [i for i in ids if groups[x][i]["status"] == groups[y][i]["status"] == "ok"]
        if not pairs:
            raise ValueError("no valid pairs")
        a, b = [np.array([[groups[g][i]["scores"][d]["score"] for d in DIMENSIONS] for i in pairs])
                for g in (x, y)]
        dist = np.concatenate([w @ (b-a)/len(pairs) for w in samples(len(pairs))])
        ci = np.quantile(dist, [.025, .975], axis=0).T.tolist()
        changes = {d: score_delta(float(a[:, j].mean()), float(b[:, j].mean()), ci[j])
                   for j, d in enumerate(DIMENSIONS)}
        result["paired"][x+"-to-"+y] = dict(n=len(pairs), scores=changes)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
