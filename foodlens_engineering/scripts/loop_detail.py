"""Diagnostic only. Add a neutral sentence or a fixed unsupported garnish to each caption."""

import argparse
import json
from pathlib import Path

from foodlens.judge import prepare_candidates
from foodlens.runtime import write_json, write_jsonl
from scripts.ensemble import indexed, sha
from scripts.loop_judge_summary import verify_blind, paired, array
from scripts.rgb_judge_compare import read_run

SUFFIXES = {
    "neutral": "The food is visible in the picture.",
    "kiwi": "A slice of green kiwi fruit sits on top.",
}


def extend(text, extra):
    text = text.strip()
    if not text or "kiwi" in text.casefold():
        raise ValueError("unsupported base caption")
    return text + (" " if text[-1] in ".!?" else ". ") + extra


def prepare(root, locked):
    src = root / "phrases/mix-new/balanced.jsonl"
    records = indexed(src)
    query = indexed(locked)
    if (
        len(query) != 60
        or not query.keys() <= records.keys()
        or any(set(x) != {"id", "image"} for x in query.values())
    ):
        raise ValueError("unexpected validation images")
    dest = root / "judge-detail"
    dest.mkdir(exist_ok=False)
    files = []
    for name, text in SUFFIXES.items():
        files.append(dest / (name + ".jsonl"))
        write_jsonl(
            files[-1],
            (dict(id=k, status="ok", caption=extend(records[k]["caption"], text)) for k in query),
        )
    prepare_candidates(locked, files, dest / "blind", seed=42)
    write_json(
        dest / "plan.json",
        dict(
            source=sha(src),
            locked=sha(locked),
            suffixes=SUFFIXES,
            purpose="Paired diagnostic of factual reliability under an unsupported visual claim. Not a system score.",
            note="Fixed after visual inspection of locked RGB thumbnails. No references, no per-image selection.",
        ),
    )


def evaluate(root):
    dest = root / "judge-detail"
    spec = json.loads((dest / "plan.json").read_text())
    lock, rows = read_run(dest)
    first, real = read_run(root / "judge-negative")
    if first != lock or spec["locked"] != lock[0] or len(rows) != 2 or spec["suffixes"] != SUFFIXES:
        raise ValueError("judge or intervention changed")
    ids = sorted(rows[0])
    src = root / "phrases/mix-new/balanced.jsonl"
    base = indexed(src)
    if len(ids) != 60 or spec["source"] != sha(src):
        raise ValueError("invalid original")
    verify_blind(dest, [dest / (k + ".jsonl") for k in SUFFIXES])
    for k, ext in SUFFIXES.items():
        vals = indexed(dest / (k + ".jsonl"))
        if set(ids) != set(vals) or any(
            vals[i]["caption"] != extend(base[i]["caption"], ext) for i in ids
        ):
            raise ValueError("mutation changed")
    control, perturbed = [array(g, ids) for g in rows]
    actual = array(real[0], ids)
    out = root / "evidence/detail-judge.json"
    if out.exists():
        raise FileExistsError(out)
    write_json(
        out,
        dict(
            n=len(ids),
            seed=42,
            bootstrap=5000,
            intervention=spec,
            original_to_neutral=paired(actual, control),
            neutral_to_kiwi=paired(control, perturbed),
            original_to_kiwi=paired(actual, perturbed),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "evaluate"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--locked", type=Path)
    a = p.parse_args()
    if a.mode == "prepare":
        if not a.locked:
            p.error("--locked required")
        prepare(a.root, a.locked)
    else:
        evaluate(a.root)
