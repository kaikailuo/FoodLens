"""Paired validation deltas. Never fit or select a model here."""
import argparse
import json
from pathlib import Path

import numpy as np

from foodlens.data import read_jsonl
from foodlens.runtime import write_json
from foodlens.schema import TOTAL_FIELDS, canonical_items, validate_record
from scripts.ensemble import indexed, sha


def samples(n, block=1, repeat=5000, seed=42):
    """Resample the same rows for each candidate. Blocks preserve nearby dish sequences."""
    rng = np.random.default_rng(seed)
    for start in range(0, repeat, 250):
        batch = min(250, repeat-start)
        bases = rng.integers(n, size=(batch, (n+block-1)//block))
        ix = ((bases[:, :, None] + np.arange(block)) % n).reshape(batch, -1)[:, :n]
        yield np.stack([np.bincount(row, minlength=n) for row in ix]).astype(float)


def score_delta(baseline, proposed, interval=None):
    delta = float(proposed-baseline)
    return dict(baseline=float(baseline), proposed=float(proposed), delta=delta,
                relative=delta/baseline if baseline else None, interval=interval)


def caption(before, after, ids):
    for obj in (before, after):
        if obj["samples"] != len(ids) or obj["per_sample"].keys() != set(ids) or obj["prediction_extras"]:
            raise ValueError("incomplete caption population")
    if before["protocol"] != after["protocol"]:
        raise ValueError("caption metric protocols differ")
    scores = {k: score_delta(v, after["scores"][k]) for k, v in before["scores"].items()}
    delta = np.array([after["per_sample"][i]["CIDEr-D"]-before["per_sample"][i]["CIDEr-D"] for i in ids])
    if not np.isclose(delta.mean(), scores["CIDEr-D"]["delta"]):
        raise ValueError("per-sample CIDEr-D does not reproduce corpus mean")
    estimates = np.concatenate([w @ delta / len(ids) for w in samples(len(ids))])
    scores["CIDEr-D"]["interval"] = np.quantile(estimates, [.025, .975]).tolist()
    return scores


def meal_values(truth, predictions, report):
    per = {r["id"]: r for r in report["per_sample"]}
    if truth.keys() != predictions.keys() or truth.keys() != per.keys():
        raise ValueError("incomplete meal comparison")
    data = []
    for key, ref in truth.items():
        pred = predictions[key].get("record")
        if validate_record(pred) or per[key]["status"] != "valid":
            raise ValueError("this paired comparison requires complete schema-valid candidates")
        true = {r["name"]: r["weight_g"] for r in canonical_items(ref["items"])}
        given = {r["name"]: r["weight_g"] for r in canonical_items(pred["items"])}
        union, matched = true.keys() | given.keys(), true.keys() & given.keys()
        errors = {k: (given.get(k, 0)-true.get(k, 0))**2 for k in union}
        data.append([per[key][j] for j in ("tp", "fp", "fn")] +
                    [sum(errors.values()), len(union), sum(errors[j] for j in matched), len(matched)] +
                    [(pred[k]-ref[k])**2 for k in TOTAL_FIELDS] +
                    [report["text"]["per_sample"][key]["CIDEr-D"]])
    return np.array(data, dtype=float)


def aggregate(totals, n):
    tp, fp, fn, union, u_n, matched, m_n = totals[:, :7].T
    return np.column_stack((2*tp/np.maximum(2*tp+fp+fn, 1), union/np.maximum(u_n, 1),
                            matched/np.maximum(m_n, 1), totals[:, 7:]/n))


def nutrition(before, after, truth, pred_before, pred_after):
    if before["protocol"] != after["protocol"]:
        raise ValueError("measurement protocols differ")
    out = caption(before["text"], after["text"], list(truth))
    for key in ("name_micro_precision", "name_micro_recall", "name_micro_f1", "name_macro_f1",
                "schema_valid_rate", "json_valid_rate", "truncation_rate"):
        out[key] = score_delta(before[key], after[key])
    for metric in ("mae", "mse"):
        for key in ("weight_matched", "weight_union"):
            out[f"{key}.{metric}"] = score_delta(before[key][metric], after[key][metric])
        for key in TOTAL_FIELDS:
            out[f"{key}.{metric}"] = score_delta(before["totals"][key][metric], after["totals"][key][metric])
    x = meal_values(truth, pred_before, before)
    y = meal_values(truth, pred_after, after)
    names = ["name_micro_f1", "weight_union.mse", "weight_matched.mse",
             *[k+".mse" for k in TOTAL_FIELDS], "CIDEr-D"]
    n = len(x)
    actual = aggregate(y.sum(0, keepdims=True), n)-aggregate(x.sum(0, keepdims=True), n)
    if not np.allclose(actual[0], [out[k]["delta"] for k in names]):
        raise ValueError("per-image counts disagree with original evaluation")
    for size, name in ((1, "interval"), (10, "block10_interval")):
        dist = np.concatenate([aggregate(w @ y, n)-aggregate(w @ x, n) for w in samples(n, size)])
        for k, ci in zip(names, np.quantile(dist, [.025, .975], axis=0).T.tolist(), strict=True):
            out[k][name] = ci
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "candidate", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--annotations", type=Path)
    p.add_argument("--predictions", nargs=2, type=Path)
    args = p.parse_args()
    before, after = [json.loads(path.read_text()) for path in (args.baseline, args.candidate)]
    if args.out.exists():
        p.error("choose a fresh output")
    if "totals" in before:
        if not args.annotations or not args.predictions:
            p.error("nutrition requires --annotations and both --predictions files")
        rows = read_jsonl(args.annotations)
        truth = {r["dish_id"]: r["target"] for r in rows}
        if len(truth) != len(rows) or any(r["split"] != "val" for r in rows):
            raise ValueError("expected unique validation rows")
        scores = nutrition(before, after, truth, *[indexed(p) for p in args.predictions])
    else:
        scores = caption(before, after, list(before["per_sample"]))
    write_json(args.out, dict(n=before["samples"], paired_bootstrap=5000, seed=42,
               metric_files=[sha(args.baseline), sha(args.candidate)], metrics=scores))


if __name__ == "__main__":
    main()
