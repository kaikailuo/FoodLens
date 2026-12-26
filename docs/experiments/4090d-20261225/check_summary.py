"""Read-only checks of the published aggregate tables. No model, data or network."""
import csv
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def one(rows, **keys):
    matches = [r for r in rows if all(r[k] == v for k, v in keys.items())]
    check(len(matches) == 1, f"Expected one row for {keys}, got {len(matches)}")
    return matches[0]


def comparison(row, n, split):
    check(row["split"] == split and int(row["n"]) == n, "Wrong population")
    value, base, delta = [Decimal(row[k]) for k in ("value", "baseline", "delta")]
    check(abs(value - base - delta) < Decimal("1e-10"), f"Delta mismatch {row}")
    return value, base, delta


def main():
    test = read("tables/test_metrics.csv")
    for metric in ("BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D"):
        row = one(test, arm="retest", vs="historical", metric=metric)
        value, base, delta = comparison(row, 4938, "Test")
        original = one(test, arm="historical", metric=metric)
        check(base == Decimal(original["value"]) and delta > 0, metric)
        if metric == "CIDEr-D":
            check(0 < Decimal(row["lo95"]) < delta < Decimal(row["hi95"]), metric)
        print(f"Test {metric}: {base:.5f} -> {value:.5f} ({delta:+.5f})")

    counts = one(read("tables/test_changes.csv"), arm="retest", vs="historical")
    up, down, tied, changed = [int(counts[k]) for k in ("improved", "worse", "equal", "changed")]
    check(up + down + tied == int(counts["images"]) == int(counts["n"]) == 4938, "Image count")
    check(up + down <= changed == 647 and changed - up - down == 2, "Caption changes")
    check(counts["failures"] == counts["truncated"] == "0", "Invalid caption output")

    meal = read("tables/meal_metrics.csv")
    coverage = read("tables/meal_coverage.csv")
    check(len(coverage) == len({r["arm"] for r in coverage}) == 16, "Meal runs")
    check(all(r["split"] == "Val" and r["n"] == "414" for r in coverage), "Meal split")
    for metric in ("weight_MAE", "kcal_MAE", "kcal_MSE", "protein_MAE"):
        row = one(meal, arm="scaled", vs="base", metric=metric, group="all")
        value, base, delta = comparison(row, 414, "Val")
        check(base == Decimal(one(meal, arm="base", group="all", metric=metric)["value"]), metric)
        high = Decimal(row["hi95"])
        if metric == "weight_MAE":
            check(high < 0, "Weight interval")
        if metric == "kcal_MAE":
            check(Decimal(row["lo95"]) < 0 < high, "Calorie interval")
        print(f"Val {metric}: {base:.2f} -> {value:.2f} ({delta:+.2f})")

    pairs = read("first-round/tables/A_increments.csv")
    for group in ("quant", "rep", "quant3"):
        row = one(pairs, group=group, arm="D", vs="C", metric="kcal_MAE")
        _, _, delta = comparison(row, 239, "Val")
        check(Decimal(row["lo95"]) < 0 < Decimal(row["hi95"]), group)
        print(f"Val {group} D-C: {delta:+.2f} kcal")
    print("Aggregate checks passed.")


if __name__ == "__main__":
    main()
