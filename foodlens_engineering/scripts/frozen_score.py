"""Seal one complete Test prediction set per task before passing it to the project scorers."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from foodlens.caption_metrics import score_record_texts
from foodlens.commands import evaluate_caption
from foodlens.data import read_jsonl
from foodlens.judge import prepare_candidates
from foodlens.metrics import evaluate_records
from foodlens.runtime import write_json, write_jsonl
from scripts.ensemble import indexed, sha
from scripts.frozen_test import load_lock, read, require


METRICS = ["BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D"]


def seal(root, plan, task, predictions, annotations):
    manifest = root/"rgb"/f"{task}-test.jsonl"
    rows = indexed(predictions)
    require(len(rows) == plan[task]["n"] and rows.keys() == indexed(manifest).keys(), "incomplete Test IDs")
    require(sha(annotations) == plan["inputs"][str(annotations)], "changed evaluation data")
    lock = root/f"{task}.sealed.json"
    provenance = dict(task=task, n=len(rows), predictions=sha(predictions), manifest=sha(manifest),
                      annotations=sha(annotations), freeze=sha(root/"freeze.json"), metrics=METRICS)
    if lock.exists():
        recorded = read(lock)
        require(all(recorded[k] == v for k, v in provenance.items()), "sealed predictions changed")
    else:
        write_json(lock, dict(**provenance, sealed_utc=datetime.now(timezone.utc).isoformat()))
    return rows


def caption(root, plan):
    predictions = root/"caption/similarity.jsonl"
    manifest = Path(plan["data"])/"caption_manifest.jsonl"
    require(sha(root/"rgb/caption-test.jsonl") == read(root/"caption/protocol.json")["manifest"],
            "different image manifest")
    seal(root, plan, "caption", predictions, manifest)
    dest = root/"caption-test.json"
    require(not dest.exists(), "previous caption score")
    judge = root/"judge"
    prepare_candidates(judge/"locked.jsonl", [predictions], judge/"blind", seed=plan["judge"]["seed"])
    evaluate_caption(SimpleNamespace(manifest=manifest, predictions=predictions, out=dest,
                                     metrics=METRICS, split="test"))
    metrics = read(dest)["per_sample"]
    write_jsonl(judge/"traditional.jsonl",
                (dict(sample_id=r["sample_id"], image_id=r["image_id"], scores=metrics[r["image_id"]])
                 for r in read_jsonl(judge/"blind/candidates.jsonl")))


def evaluate_meal(truth, predictions, path):
    require(not path.exists(), "previous nutrition score")
    require(truth.keys() == predictions.keys(), "unmatched nutrition IDs")
    scores = evaluate_records(truth, predictions)
    scores["text"] = score_record_texts(truth, predictions, metrics=METRICS)
    write_json(path, scores)
    print(path.name, len(truth), scores["name_micro_f1"], scores["text"]["scores"])


def nutrition(root, plan):
    annotations = Path(plan["data"])/"annotations/test.jsonl"
    source = root/"nutrition.jsonl"
    require(sha(source) == read(root/"nutrition.protocol.json")["sha256"], "different predictions")
    predictions = seal(root, plan, "nutrition", source, annotations)
    rows = read_jsonl(annotations)
    require(all(r["split"] == "test" for r in rows), "mixed splits")
    truth = {r["dish_id"]: r["target"] for r in rows}
    require(len(truth) == len(rows) == plan["nutrition"]["n"], "wrong population")
    exclusion = set(plan["nutrition"]["excluded_diagnostic_ids"])
    require(len(exclusion) == 12 and exclusion < truth.keys(), "wrong diagnostic exclusions")
    full = root/"nutrition-test.json"
    evaluate_meal(truth, predictions, full)
    keep = {k: v for k, v in truth.items() if k not in exclusion}
    evaluate_meal(keep, {k: predictions[k] for k in keep}, root/"nutrition-supplement.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["caption", "nutrition"])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    root = args.out.absolute()
    (caption if args.task == "caption" else nutrition)(root, load_lock(root))
