"""Validation inference policies. No reference annotations or per-row overrides."""

import argparse
import json
from pathlib import Path
from statistics import median
import numpy as np

from foodlens.runtime import write_json, write_jsonl
from foodlens.schema import assemble
from scripts.ensemble import indexed, sha
from scripts.rgb_nutrition import support
from scripts.rgb_portions import fuse


def block(path, keys):
    protocol = json.loads((path / "protocol.json").read_text())
    scores = json.loads((path / "neural_scores.json").read_text())
    if scores["ids"] != keys:
        raise ValueError("unaligned scores")
    arrays = {
        key: np.asarray(scores[key], dtype=float)
        for key in ("presence", "mass", "totals", "count")
        if key in scores
    }
    if not all(np.all(np.isfinite(v)) and len(v) == len(keys) for v in arrays.values()):
        raise ValueError("invalid arrays")
    return protocol["vocabulary"], arrays


def mix(groups, weights):
    if len(groups) != len(weights) or min(weights) < 0 or abs(sum(weights) - 1.0) > 1e-6:
        raise ValueError("invalid blend")
    result = {}
    for key in ("presence", "mass", "totals", "count"):
        parts = [(w, g[key]) for w, g in zip(weights, groups, strict=True) if key in g and w > 0]
        if parts:
            result[key] = sum(w * v for w, v in parts) / sum(w for w, _ in parts)
    return result


def choose(
    names,
    prob,
    mass,
    totals,
    count,
    rows,
    threshold=0.25,
    vote=0.08,
    minimum=0.0,
    portion=0.20,
    shrink=0.45,
):
    votes = support(rows)
    frequency = (
        np.array([len(votes.get(n, [])) / len(rows) for n in names]) if rows else np.zeros(len(names))
    )
    scores = (1 - vote) * np.asarray(prob) + vote * frequency
    order = np.argsort(-scores, kind="stable")
    n = max(1, int(np.count_nonzero(scores >= threshold)), round(minimum * count))
    items = {}
    for j in order[:n]:
        est = mass[j]
        if frequency[j]:
            share = portion * frequency[j]
            est = (1 - share) * est + share * median(votes[names[j]])
        items[names[j]] = max(0.1, est * (1 - shrink * (1 - scores[j])))
    return items, totals


def output(names, arr, ids, sources, policy):
    records = []
    for i, key in enumerate(ids):
        p, m, t = [arr[field][i] for field in ("presence", "mass", "totals")]
        rows = [s[key] for s in sources]
        if policy.get("legacy"):
            cfg = dict(kernel_weight=0.0, vote_weight=0.12, total_shares=[1.0] * 5, threshold=0.25)
            variants = fuse(names, p, m, t, arr, i, rows, cfg)
            items, nums = next((v, t) for mode, v, t in variants if mode == "neural_vote")
        else:
            count = max(1.0, arr["count"][i]) if "count" in arr else sum(p)
            items, nums = choose(names, p, m, t, count, rows, **policy)
        record = assemble(
            [dict(name=n, weight_g=float(g)) for n, g in items.items()], [round(nums[0]), *nums[1:]]
        )
        records.append(dict(id=key, record=record, status="ok"))
    return records


def main(args):
    manifest = indexed(args.manifest)
    if any(set(row) != {"id", "image"} for row in manifest.values()):
        raise ValueError("expected image-only manifest")
    sources = [indexed(path) for path in args.sources]
    if any(rows.keys() != manifest.keys() for rows in sources):
        raise ValueError("misaligned source predictions")
    keys = list(manifest)
    signatures = [sha(p) for p in args.sources]
    arrays = []
    vocab = None
    for folder in args.models:
        names, arr = block(folder, keys)
        meta = json.loads((folder / "protocol.json").read_text())
        if (arrays and names != vocab) or meta.get("sources", signatures) != signatures:
            raise ValueError("inconsistent vocabulary or prior models")
        vocab = names
        arrays.append(arr)
    args.out.mkdir(exist_ok=False, parents=True)
    plans = json.loads(args.config.read_text())
    for tag, policy in plans.items():
        merged = mix(arrays, policy["weights"])
        data = output(vocab, merged, keys, sources, policy["policy"])
        write_jsonl(args.out / f"{tag}.jsonl", data)
    write_json(
        args.out / "protocol.json",
        dict(
            manifest=sha(args.manifest),
            sources=signatures,
            plans=plans,
            models=[sha(f / "neural_scores.json") for f in args.models],
            samples=len(keys),
            predictions={p.name: sha(p) for p in args.out.glob("*.jsonl")},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "out", "config"):
        p.add_argument("--" + key, required=True, type=Path)
    for key in ("models", "sources"):
        p.add_argument("--" + key, nargs="+", required=True, type=Path)
    main(p.parse_args())
