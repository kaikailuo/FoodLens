"""Re-evaluate the frozen development outputs without any GPU or Test predictions."""
import argparse
import json
from pathlib import Path

from foodlens.caption_metrics import score_captions, score_record_texts
from foodlens.ensemble import fuse_records, rank_caption
from foodlens.metrics import evaluate_records
from foodlens.runtime import write_json, write_jsonl
from scripts.ensemble import indexed, sha

ARMS = ("cider-entity", "cider", "entity", "cider-clip")
METRICS = ["BLEU-4", "ROUGE-L", "CIDEr-D", "METEOR"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def aligned(sources, expected):
    if not expected or any(s.keys() != expected.keys() for s in sources):
        raise ValueError("unequal populations or missing rows")


def captions(archive, out, metrics):
    screen = archive / "scst-reward-screen-v1"
    base = archive / "b-scst-screen-v1"
    inputs = [(base/"baseline_predictions.jsonl", screen/"baseline-supplemental.json")]
    inputs += [(screen/k/"predictions-100.jsonl", screen/k/"supplemental-100.json") for k in ARMS]
    candidates = [indexed(p) for p, _ in inputs]
    # Project the archived diagnostics onto the image/text cosine only.
    # Never pass references, entities, or reference-based metrics into the ranker.
    scores = [{i: v["CLIPScore"] for i, v in read(path)["per_sample"].items()} for _, path in inputs]
    aligned(candidates + scores, candidates[0])
    selected = {i: rank_caption([m[i] for m in candidates], [s[i] for s in scores]) for i in candidates[0]}
    subset = base/"validation_subset.jsonl"
    if sha(subset) != read(screen/"plan.json")["subset_sha256"]:
        raise ValueError("different validation subset")
    rows = indexed(subset)
    if len(rows) != 512 or any(r["split"] != "val" for r in rows.values()):
        raise ValueError("expected the archived 512-image validation subset")
    aligned([selected], rows)
    refs = {i: [r["caption"]] for i, r in rows.items()}
    write_jsonl(out/"caption.jsonl", (dict(id=i, **r) for i, r in selected.items()))
    result = score_captions(refs, {i: r["caption"] for i, r in selected.items()}, metrics=metrics)
    write_json(out/"caption.json", result)
    return {"B": read(base/"baseline_metrics.json")["text"]["scores"], "ranked": result["scores"]}


def nutrition(archive, data, out, metrics):
    stage = archive/"prompt-lora-stage4/run-20261201T173528Z/matrix414"
    paths = [stage/k/"predictions.jsonl" for k in "CDEF"]
    paths.append(archive/"required-20261125-accelerated/hybrid-transfer/validation_predictions.jsonl")
    predictions = [indexed(p) for p in paths]
    aligned(predictions, predictions[0])
    sources = {"F": predictions[3]}
    sources["adaptive"] = {i: fuse_records([p[i] for p in predictions]) for i in predictions[0]}
    with (data/"annotations/val.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    truth = {r["dish_id"]: r["target"] for r in rows}
    if len(rows) != len(truth) or len(truth) != 414 or any(r["split"] != "val" for r in rows):
        raise ValueError("expected the complete 414-image validation set")
    aligned(predictions, truth)
    summaries = {}
    for name, preds in sources.items():
        write_jsonl(out/f"{name}.jsonl", (dict(r, id=i) for i, r in preds.items()))
        result = evaluate_records(truth, preds)
        result["text"] = score_record_texts(truth, preds, metrics=metrics)
        write_json(out/f"{name}.json", result)
        summaries[name] = {k: result[k] for k in ("name_micro_f1", "name_macro_f1",
            "name_micro_precision", "name_micro_recall", "schema_valid_rate", "empty_record_rate",
            "weight_union", "weight_matched", "totals")}
        summaries[name]["text"] = result["text"]["scores"]
    write_json(out/"nutrition_sources.json", {"order": ["C", "D", "E", "F", "Hybrid last epoch 18"],
                                               "sha256": [sha(p) for p in paths]})
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("../data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-meteor", action="store_true", help="fast CPU smoke only")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    metrics = METRICS[:-1] if args.skip_meteor else METRICS
    summary = {"split": "validation only", "caption": captions(args.archive, args.out, metrics),
               "nutrition": nutrition(args.archive, args.data_root, args.out, metrics)}
    write_json(args.out/"summary.json", summary)


if __name__ == "__main__":
    main()
