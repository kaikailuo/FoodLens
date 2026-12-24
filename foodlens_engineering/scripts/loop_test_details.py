"""Descriptive Test diagnostics. Inputs must already be scored and sealed."""

import numpy as np
from foodlens.data import read_jsonl
from foodlens.runtime import write_json
from foodlens.schema import TOTAL_FIELDS, canonical_items
from scripts.ensemble import indexed, sha
from scripts.frozen_test import read, require
from scripts.loop_formal import check, layout
from scripts.rgb_compare import samples, score_delta


def grade(rows, preds):
    values = []
    for r in rows:
        ref = r["target"]
        given = preds[r["dish_id"]]["record"]

        def amounts(d):
            return {a["name"]: a["weight_g"] for a in canonical_items(d["items"])}

        a, b = amounts(ref), amounts(given)
        both, union = a.keys() & b.keys(), a.keys() | b.keys()
        e = {k: abs(a.get(k, 0) - b.get(k, 0)) for k in union}
        f1 = 2 * len(both) / (len(a) + len(b)) if union else 1.0
        values.append(
            [
                len(both),
                len(b) - len(both),
                len(a) - len(both),
                f1,
                sum(e.values()),
                len(union),
                sum(e[k] for k in both),
                len(both),
                *[abs(given[k] - ref[k]) for k in TOTAL_FIELDS],
            ]
        )
    return np.array(values)


def aggregate(x, counts):
    tp, fp, fn, macro, union, un, matched, mn = x[:, :8].T

    def divide(a, b):
        return a / np.maximum(b, 1)

    return np.column_stack(
        [
            divide(tp, tp + fp),
            divide(tp, tp + fn),
            divide(macro, counts),
            divide(union, un),
            divide(matched, mn),
            x[:, 8:] / np.maximum(1, np.asarray(counts).reshape(-1, 1)),
        ]
    )


def cases(diff):
    return dict(
        higher=int((diff > 0).sum()),
        tied=int((diff == 0).sum()),
        lower=int((diff < 0).sum()),
        mean=float(diff.mean()),
        median=float(np.median(diff)),
    )


def run(loc, plan):
    root, old = loc["N"], loc["F"] / "test"
    source = loc["DATA"] / "annotations/test.jsonl"
    require(sha(source) == plan["files"][str(source)], "test split changed")
    report = read(root / "comparison.json")
    require(report["freeze"] == sha(root / "freeze.json"), "wrong comparison")
    for k, v in report["reports"].items():
        require(sha(root / k) == v, "scored output changed")
    rows = read_jsonl(source)
    before = grade(rows, indexed(old / "nutrition.jsonl"))
    after = grade(rows, indexed(root / "meal/nutrition.jsonl"))
    n = len(rows)
    keys = [
        "name_micro_precision",
        "name_micro_recall",
        "name_macro_f1",
        "weight_union.mae",
        "weight_matched.mae",
        *[k + ".mae" for k in TOTAL_FIELDS],
    ]
    x, y = [aggregate(data.sum(0, keepdims=True), n)[0] for data in (before, after)]
    ref = report["results"]["meal"]
    for i, key in enumerate(keys):
        require(
            np.allclose([x[i], y[i]], [ref[key]["baseline"], ref[key]["proposed"]]),
            "inconsistent metrics",
        )
    dist = np.concatenate([aggregate(w @ after, n) - aggregate(w @ before, n) for w in samples(n, 10)])
    ci = np.quantile(dist, [0.025, 0.975], axis=0).T
    extra = {k: score_delta(x[i], y[i], ci[i].tolist()) for i, k in enumerate(keys)}
    sizes = before[:, 0] + before[:, 2]
    cohorts = {}
    for label, mask in [
        ("one", sizes == 1),
        ("two_to_four", (sizes > 1) & (sizes <= 4)),
        ("five_plus", sizes >= 5),
    ]:
        data = dict(n=int(mask.sum()))
        for tag, scores in (("previous", before), ("final", after)):
            group = scores[mask]
            tp, fp, fn = group[:, :3].sum(0)
            data[tag] = dict(
                micro_f1=2 * tp / (2 * tp + fp + fn),
                kcal_mae=group[:, 8 + TOTAL_FIELDS.index("total_calories_kcal")].mean(),
            )
        cohorts[label] = data
    changes = {}
    for tag, baseline in (
        ("ce", loc["U"] / "caption-test.json"),
        ("full", old / "caption-test.json"),
        ("ce_ranked", root / "ce-test.json"),
    ):
        a = read(baseline)["per_sample"]
        b = read(root / (tag + "-test.json"))["per_sample"]
        require(set(a) == set(b) and len(a) == 4938, "nonmatching captions")
        changes[tag] = cases(np.array([b[k]["CIDEr-D"] - a[k]["CIDEr-D"] for k in a]))
    totals = {key: cases(after[:, i + 8] - before[:, i + 8]) for i, key in enumerate(TOTAL_FIELDS)}
    return dict(
        n=n,
        block=10,
        draws=5000,
        seed=42,
        more_metrics=extra,
        ingredients=cohorts,
        per_image_f1=cases(after[:, 3] - before[:, 3]),
        absolute_error_deltas=totals,
        caption_cider_changes=changes,
        note="For ce_ranked only, the reference for per-image change is this round's unranked CE model.",
    )


if __name__ == "__main__":
    loc = layout()
    dest = loc["N"] / "diagnostics.json"
    require(not dest.exists(), "existing diagnostics")
    write_json(dest, run(loc, check(loc)))
