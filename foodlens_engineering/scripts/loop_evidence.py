"""Collect complete validation runs and diagnose quantity and recognition errors."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from foodlens.data import read_jsonl
from foodlens.runtime import write_json
from foodlens.schema import TOTAL_FIELDS, canonical_items
from scripts.ensemble import indexed, sha
from scripts.rgb_compare import samples, meal_values, aggregate, score_delta


def read(p):
    return json.loads(p.read_text())


def quantitative(root, truth, prefix="quant"):
    arr = {}
    ref = np.array([[v[k] for k in TOTAL_FIELDS] for v in truth.values()])
    config = []
    for name in ("direct", "control", "difference") if prefix == "quant" else ("control", "difference"):
        folder = root / (prefix + "-" + name)
        a = read(folder / "quantities.json")
        if a["ids"] != list(truth):
            raise ValueError("quantity rows misaligned")
        arr[name] = (np.array(a["totals"]) - ref) ** 2
        if arr[name].shape != ref.shape or not np.isfinite(arr[name]).all():
            raise ValueError("invalid totals")
        protocol = read(folder / "protocol.json")
        conf = protocol["config"].copy()
        if name != "direct":
            weight = conf.pop("pair_weight")
            if (name == "control" and weight != 0) or (name == "difference" and weight <= 0):
                raise ValueError("pair control changed")
            config.append([conf, protocol["pairs"], protocol["features"]])
    if config[0] != config[1]:
        raise ValueError("unmatched pair settings")
    delta = arr["difference"] - arr["control"]
    dist = np.concatenate([w @ delta / len(delta) for w in samples(len(delta), 10)])
    intervals = np.quantile(dist, [0.025, 0.975], axis=0).T.tolist()
    mse = {name: dict(zip(TOTAL_FIELDS, a.mean(0).tolist(), strict=True)) for name, a in arr.items()}
    return {
        "pairs": config[0][1],
        "mse": mse,
        "control_to_difference": {
            k: score_delta(mse["control"][k], mse["difference"][k], ci)
            for k, ci in zip(TOTAL_FIELDS, intervals, strict=True)
        },
    }


def strata(truth, paths):
    sizes = np.array([len(canonical_items(d["items"])) for d in truth.values()])
    result = {}
    for name, path in paths.items():
        vals = meal_values(truth, indexed(path.with_suffix(".jsonl")), read(path))
        out = {}
        for group, mask in (
            ("all", sizes >= 0),
            ("one", sizes == 1),
            ("two_to_four", (sizes >= 2) & (sizes <= 4)),
            ("five_plus", sizes >= 5),
        ):
            n = int(mask.sum())
            if n == 0:
                continue
            totals = vals[mask].sum(0, keepdims=True)
            v = aggregate(totals, n)[0]
            out[group] = dict(
                n=n,
                tp=int(totals[0, 0]),
                fp=int(totals[0, 1]),
                fn=int(totals[0, 2]),
                micro_f1=v[0],
                weight_union_mse=v[1],
                weight_matched_mse=v[2],
                kcal_mse=v[3 + list(TOTAL_FIELDS).index("total_calories_kcal")],
            )
        result[name] = out
    return result


def inventory(root, base):
    prior = [
        base / "cap-dual/beam-0.json",
        base / "cap-mix-rl/similarity.json",
        base / "nut-multi/inclusive.json",
    ]
    paths = prior + sorted(
        p
        for pattern in (
            "*/top.json",
            "*/rank.json",
            "recheck-*/switch.json",
            "recipes*/*.json",
            "semantic/*.json",
            "phrases/*/*.json",
        )
        for p in root.glob(pattern)
        if p.name not in ("protocol.json", "crop_scores.json")
    )
    for p in paths:
        report = read(p)
        if "samples" not in report or "scores" not in report.get("text", report):
            raise ValueError(f"missing metrics at {p}")
        cap = "totals" not in report
        n = report["samples"]
        if n != (1993 if cap else 414) or report["prediction_extras"]:
            raise ValueError("unexpected validation population")
        row = dict(
            task="caption" if cap else "nutrition",
            run=("previous/" + str(p.relative_to(base)) if p in prior else str(p.relative_to(root))),
            n=n,
            **report.get("text", report)["scores"],
            metric_sha256=sha(p),
        )
        if cap:
            row["missing"] = report["missing"]
        else:
            row.update(
                {
                    k: report[k]
                    for k in (
                        "name_micro_precision",
                        "name_micro_recall",
                        "name_micro_f1",
                        "name_macro_f1",
                        "tp",
                        "fp",
                        "fn",
                        "schema_valid_rate",
                        "json_valid_rate",
                        "missing_predictions",
                        "inference_failed",
                        "truncation_rate",
                    )
                }
            )
            for key in ("weight_matched", "weight_union", *TOTAL_FIELDS):
                for measure in ("mse", "mae"):
                    row[key + "." + measure] = (report if key in report else report["totals"])[key][
                        measure
                    ]
        yield row


def by_hint(root, base, manifest):
    # Outcome diagnostics only. Never pass these groups to a model or ranker.
    rows = {r["id"]: r["category"] for r in read_jsonl(manifest) if r["split"] == "val"}
    cats = indexed(base / "cap-text/probe/categories.jsonl")
    if rows.keys() != cats.keys() or len(rows) != 1993:
        raise ValueError("unexpected category keys")
    group = {
        k: (
            "withheld"
            if r["confidence"][0] < 0.30
            else "correct"
            if r["categories"][0] == rows[k]
            else "wrong"
        )
        for k, r in cats.items()
    }
    result = {}
    for mode in ("ce", "scst"):
        old, new = [
            read(root / f"{name}-{mode}/top.json")["per_sample"] for name in ("without-hint", "decoded")
        ]
        if old.keys() != rows.keys() or new.keys() != rows.keys():
            raise ValueError("missing caption outputs")
        delta = {}
        for tag in ("correct", "wrong", "withheld"):
            ids = [k for k, v in group.items() if v == tag]
            if not ids:
                continue
            diff = np.array([new[k]["CIDEr-D"] - old[k]["CIDEr-D"] for k in ids])
            delta[tag] = dict(
                n=len(ids), mean=float(diff.mean()), better=int(sum(diff > 0)), worse=int(sum(diff < 0))
            )
        result[mode] = delta
    return result


def run(root, base, annotations, out):
    rows = read_jsonl(annotations)
    truth = {r["dish_id"]: r["target"] for r in rows}
    if len(rows) != len(truth) or len(rows) != 414 or any(r["split"] != "val" for r in rows):
        raise ValueError("expected original validation split")
    paths = {
        "previous": base / "nut-multi/inclusive.json",
        "strict": root / "recipes/combined.json",
        "recall": root / "recipes/recall.json",
        "final": root / "recipes2/base_recall.json",
    }
    result = dict(
        validation_sha256=sha(annotations),
        block_size=10,
        bootstrap=5000,
        seed=42,
        quantity=quantitative(root, truth),
        complexity=strata(truth, paths),
    )
    if (root / "rep-control").exists():
        result["replication"] = quantitative(root, truth, "rep")
    if (root / "without-hint-scst").exists():
        result["caption_hint"] = by_hint(
            root, base, annotations.parent.parent / "caption_manifest.jsonl"
        )
    table = list(inventory(root, base))
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "diagnostics.json", result)
    keys = list(dict.fromkeys(k for row in table for k in row))
    with (out / "validation.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(table)
    print("Validation variants", len(table))
    for k, v in result["quantity"]["control_to_difference"].items():
        print(k, round(v["delta"], 2), np.round(v["interval"], 2))
    for name, groups in result["complexity"].items():
        print(
            name, [(k, g["n"], round(g["micro_f1"], 4), round(g["kcal_mse"])) for k, g in groups.items()]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "base", "annotations", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
