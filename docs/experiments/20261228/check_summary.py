"""Check the 28 December tables without data, models or third-party packages."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def digest(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


def close(value, expected, tol=1e-9):
    assert math.isclose(float(value), float(expected), abs_tol=tol, rel_tol=1e-12), (value, expected)


def validation():
    results = rows("validation/metrics/results.csv")
    protocol = read("validation/metrics/protocol.json")
    assert len(results) == len(protocol["candidates"]) == 170
    assert {r["arm"] for r in results} == set(protocol["candidates"])
    assert protocol["n"] == 414 and protocol["split"] == "val"
    for row in results:
        assert int(row["samples"]) == protocol["n"]
        tp, fp, fn = (int(row[key]) for key in ("tp", "fp", "fn"))
        close(row["name_micro_f1"], 2 * tp / (2 * tp + fp + fn))
    pairs = rows("validation/metrics/bootstrap.csv")
    assert len(pairs) == len({(r["arm"], r["vs"], r["metric"]) for r in pairs}) == 17205
    for row in pairs:
        close(row["delta"], float(row["value"]) - float(row["baseline"]))
        assert float(row["lo95"]) <= float(row["hi95"])
    print("PASS validation: 170 configurations and 17,205 contrasts")


def frozen_test():
    inputs = read("s3/server/freeze.json")["inputs"]
    assert digest("s3/server/freeze.json") == read("s3/server/S3.sealed.json")["freeze"]
    assert digest("s3/server/run_s3.py") == inputs["script"]
    for item in read("validation/provenance/sources.json"):
        assert inputs["source"][item["file"]] == item["sha256"]
    table = rows("s3/paired_scores.csv")
    assert len(table) == 50
    for n in ("506", "494"):
        subset = {r["metric"]: r for r in table if r["n"] == n}
        assert len(subset) == 25
        paired = read(f"s3/server/paired-{n}.json")
        for name, row in subset.items():
            close(row["S3_minus_S0"], float(row["S3"]) - float(row["S0"]))
            if name in ("tp", "fp", "fn"):
                continue
            for column, key in (("S0", "baseline"), ("S3", "proposed"), ("S3_minus_S0", "delta")):
                close(row[column], paired[name][key])
            bounds = paired[name].get("block10_interval")
            if bounds:
                close(row["block10_lo95"], bounds[0])
                close(row["block10_hi95"], bounds[1])
    print("PASS frozen test: source manifests, freeze seal and 50 paired rows")


def caption():
    stages = rows("caption/FoodLens-10-nodes.csv")
    assert [int(r["序号"]) for r in stages] == list(range(1, 11))
    assert all(r["测试图数"] == "4938" for r in stages)
    assert digest("caption/plan.json") == read("caption/beam/plan.json")["prior_plan"]
    assert digest("caption/beam/plan.json") == read("caption/beam/sealed.json")["plan"]
    analysis = read("caption/beam/analysis.json")
    arms = rows("caption/beam/metrics.csv")
    assert [r["组别"] for r in arms] == list("ABCD")
    for row in arms:
        for key, value in analysis["arms"][row["组别"]]["scores"].items():
            close(row[key], value, 5e-6)
            if row["组别"] == "D":
                close(stages[3][key], value, 5e-6)
    contrasts = rows("caption/beam/contrasts.csv")
    assert len(contrasts) == 6
    for row in contrasts:
        source = analysis["contrasts"][row["对比"]]
        close(row["CIDEr-D 差值"], source["delta"], 5e-6)
        close(row["95% 区间下限"], source["interval"][0], 5e-6)
        close(row["95% 区间上限"], source["interval"][1], 5e-6)
    print("PASS caption: 10 stages, 4 decoding arms and 6 paired contrasts")


def judge_delta():
    images = rows("judge-delta/judge_per_image.csv")
    assert len(images) == len({r["image_id"] for r in images}) == 60
    changed = [r for r in images if r["previous_caption"] != r["final_caption"]]
    assert len(changed) == 14
    changes = rows("judge-delta/judge_changes.csv")
    dimensions = read("judge-delta/judge/plan.json")["dimensions"] + ["CIDEr-D"]
    assert len(changes) == 10
    assert {(r["subset"], r["dimension"]) for r in changes} == {
        (subset, key) for subset in ("locked60", "different14") for key in dimensions
    }
    for row in changes:
        group = {"locked60": images, "different14": changed}[row["subset"]]
        key = row["dimension"]
        old, new = ("previous_cider_d", "final_cider_d") if key == "CIDEr-D" else (
            "old_5090_" + key, "new_5090_" + key
        )
        close(row["old"], fmean(float(r[old]) for r in group))
        close(row["new"], fmean(float(r[new]) for r in group))
        close(row["delta"], float(row["new"]) - float(row["old"]))
    scores = {(r["arm"], r["field"]): r for r in rows("judge-delta/delta_scores.csv")}
    contrasts = rows("judge-delta/delta_contrasts.csv")
    assert len(scores) == 20 and len(contrasts) == 75
    for row in contrasts:
        left, right = row["comparison"].split("-")
        metric, field = row["metric"], row["field"]
        assert int(row["n"]) == (239 if metric == "increment_MAE" else 414)
        close(row["value"], scores[left, field][metric])
        close(row["baseline"], scores[right, field][metric])
        close(row["difference"], float(row["value"]) - float(row["baseline"]))
    print("PASS Judge and QuantityNet: 60 paired scores and 75 validation contrasts")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    validation()
    frozen_test()
    caption()
    judge_delta()
