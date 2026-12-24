"""Score sealed predictions once, with the same Test denominators and paired deltas as the archive."""

from argparse import ArgumentParser
from types import SimpleNamespace
import numpy as np
from scipy.stats import spearmanr

from foodlens.commands import evaluate_caption
from foodlens.data import read_jsonl
from foodlens.judge import DIMENSIONS
from foodlens.runtime import write_json, write_jsonl
from scripts.ensemble import indexed, sha
from scripts.frozen_score import evaluate_meal
from scripts.frozen_test import read, require
from scripts.loop_formal import layout, check, seal
from scripts.loop_judge_summary import paired, verify_blind
from scripts.rgb_compare import caption, nutrition
from scripts.rgb_judge_compare import read_run


def score(tag, loc, plan):
    root = loc["N"]
    require((root / (tag + ".sealed.json")).is_file(), "missing prediction seal")
    prediction = seal(loc, plan, tag)
    meal = tag == "meal"
    ref = loc["DATA"] / ("annotations/test.jsonl" if meal else "caption_manifest.jsonl")
    require(sha(ref) == plan["files"][str(ref)], "annotation source changed")
    dest = root / (tag + "-test.json")
    require(not dest.exists(), "refusing to replace an evaluation")
    if meal:
        rows = read_jsonl(ref)
        truth = {r["dish_id"]: r["target"] for r in rows}
        preds = indexed(prediction)
        require(
            len(truth) == len(rows) == 506 and all(v["split"] == "test" for v in rows),
            "incorrect Test population",
        )
        evaluate_meal(truth, preds, dest)
        omit = set(plan["excluded"])
        require(len(omit) == 12 and omit < truth.keys(), "diagnostic subset changed")
        rest = {k: v for k, v in truth.items() if k not in omit}
        evaluate_meal(rest, {k: preds[k] for k in rest}, root / "meal-494.json")
    else:
        evaluate_caption(
            SimpleNamespace(
                manifest=ref,
                predictions=prediction,
                out=dest,
                metrics=plan["configuration"]["metrics"],
                split="test",
            )
        )
        if tag in plan["configuration"]["judge"]["arms"]:
            judge = root / ("judge-" + tag)
            if (judge / "blind/candidates.jsonl").exists():
                traditional(root, tag)
    seal(loc, plan, tag)
    print("scored", tag, read(dest).get("scores", {}))


def traditional(root, tag):
    folder = root / ("judge-" + tag)
    output = folder / "traditional.jsonl"
    scores = read(root / (tag + "-test.json"))["per_sample"]
    payload = [
        dict(sample_id=r["sample_id"], image_id=r["image_id"], scores=scores[r["image_id"]])
        for r in read_jsonl(folder / "blind/candidates.jsonl")
    ]
    if output.exists():
        require(payload == read_jsonl(output), "traditional scores changed")
    else:
        write_jsonl(output, payload)


def compare(loc, plan):
    root, old = loc["N"], loc["F"] / "test"
    for tag in ("ce", "ce_ranked", "full", "meal"):
        require((root / (tag + ".sealed.json")).exists(), "unsealed")
        seal(loc, plan, tag)
    out = root / "comparison.json"
    require(not out.exists(), "existing comparison")
    results = {}
    for name, previous, candidate in [
        ("ce", loc["U"] / "caption-test.json", root / "ce-test.json"),
        ("ce_ranked", loc["U"] / "caption-test.json", root / "ce_ranked-test.json"),
        ("full", old / "caption-test.json", root / "full-test.json"),
        ("reranking_only", root / "ce-test.json", root / "ce_ranked-test.json"),
        ("system_gap", root / "ce-test.json", root / "full-test.json"),
    ]:
        a, b = read(previous), read(candidate)
        ids = list(a["per_sample"])
        require(len(ids) == 4938 and not a["missing"] and not b["missing"], "caption cohort mismatch")
        results[name] = caption(a, b, ids)
    before, after = indexed(old / "nutrition.jsonl"), indexed(root / "meal/nutrition.jsonl")
    source = loc["DATA"] / "annotations/test.jsonl"
    require(sha(source) == plan["files"][str(source)], "changed data")
    all_truth = {r["dish_id"]: r["target"] for r in read_jsonl(source)}
    for name, a, b, remove in [
        ("meal", old / "nutrition-test.json", root / "meal-test.json", []),
        ("meal_494", old / "nutrition-supplement.json", root / "meal-494.json", plan["excluded"]),
    ]:
        truth = {k: v for k, v in all_truth.items() if k not in remove}
        results[name] = nutrition(
            read(a), read(b), truth, {k: before[k] for k in truth}, {k: after[k] for k in truth}
        )
    quality = {}
    for tag in ("ce", "ce_ranked", "full"):
        rows = read_jsonl(root / plan["configuration"]["caption_outputs"][tag])
        quality[tag] = dict(
            n=len(rows),
            failed=sum(r.get("status") != "ok" or not r.get("caption", "").strip() for r in rows),
            truncated=sum(bool(r.get("truncated")) for r in rows),
        )
    write_json(
        out,
        dict(
            freeze=sha(root / "freeze.json"),
            paired_draws=5000,
            seed=42,
            results=results,
            quality=quality,
            reports={p.name: sha(p) for p in [*root.glob("*-test.json"), root / "meal-494.json"]},
        ),
    )
    for name, d in results.items():
        k = "name_micro_f1" if name.startswith("meal") else "CIDEr-D"
        print(name, k, d[k])


def judge(loc, plan):
    old, root = loc["F"] / "test", loc["N"]
    results = {}
    folders = {"previous": old / "judge", "ce": root / "judge-ce", "full": root / "judge-full"}
    paths = {
        "previous": old / "caption/similarity.jsonl",
        "ce": root / "ce/beam-0.jsonl",
        "full": root / "phrases/full/balanced.jsonl",
    }
    common = None
    ids = sorted(indexed(old / "judge/locked.jsonl"))
    require(len(ids) == 60, "wrong population")
    for tag, folder in folders.items():
        verify_blind(folder, [paths[tag]])
        lock, arms = read_run(folder)
        if common is None:
            common = lock
        require(
            lock == common and len(arms) == 1 and set(arms[0]) == set(ids), "different judge conditions"
        )
        results[tag] = arms[0]
        if tag != "previous":
            traditional(root, tag)

    def matrix(kind, subset):
        return np.asarray(
            [[results[kind][i]["scores"][dim]["score"] for dim in DIMENSIONS] for i in subset], float
        )

    valid = {k: [i for i in ids if rows[i]["status"] == "ok"] for k, rows in results.items()}
    means = {}
    corr = {}
    for tag, indices in valid.items():
        require(indices, "no valid judgment")
        a = matrix(tag, indices)
        means[tag] = dict(zip(DIMENSIONS, a.mean(0).tolist(), strict=True))
        report = read(old / "caption-test.json" if tag == "previous" else root / (tag + "-test.json"))
        cid = np.array([report["per_sample"][i]["CIDEr-D"] for i in indices])
        corr[tag] = {
            d: float(spearmanr(cid, a[:, j]).statistic) if np.ptp(a[:, j]) and np.ptp(cid) else None
            for j, d in enumerate(DIMENSIONS)
        }
    pairs = {}
    for left, right in (("previous", "full"), ("ce", "full")):
        joint = sorted(set(valid[left]) & set(valid[right]))
        pairs[left + "_to_" + right] = {
            "n": len(joint),
            "changes": paired(matrix(left, joint), matrix(right, joint)),
        }
    out = root / "judge-comparison.json"
    require(not out.exists(), "previous judge comparison")
    write_json(
        out,
        dict(
            images=len(ids),
            lock=common[0],
            backend=common[1],
            rubric=common[2],
            valid={k: len(v) for k, v in valid.items()},
            means=means,
            comparisons=pairs,
            cider_spearman=corr,
        ),
    )
    print(means)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("ce", "ce_ranked", "full", "meal", "compare", "judge"))
    stage = p.parse_args().stage
    loc = layout()
    plan = check(loc)
    if stage == "compare":
        compare(loc, plan)
    elif stage == "judge":
        judge(loc, plan)
    else:
        score(stage, loc, plan)
