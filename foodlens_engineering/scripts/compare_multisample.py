"""Compare the validation-only 3 x 100 step caption runs, including archived controls."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from foodlens.data import sha256
from foodlens.ensemble import repeated_trigram
from foodlens.runtime import write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def require(value, message):
    if not value:
        raise ValueError(message)


def check_rewards(folder, method, k, order):
    """Verify grouping, baselines, sampling order and full training budget."""
    first, seen = None, []
    for step, row in enumerate(lines(folder / "train.jsonl"), 1):
        rewards = row["rewards"]
        require(row["update"] == step and len(rewards) == 16*k, f"bad batch in {folder} at {step}")
        require(math.isfinite(row["gradient_norm"]) and all(map(math.isfinite, row["loss_parts_batch_mean"].values())),
                f"nonfinite update in {folder}")
        if step == 1:
            first = row
        for offset in range(0, len(rewards), k):
            group = rewards[offset:offset+k]
            seen.append(group[0]["id"])
            total = sum(x["reward"] for x in group)
            for j, x in enumerate(group):
                require(x["id"] == seen[-1] and x.get("sample_index", 0) == j, "bad sample ordering")
                if method == "rloo":
                    target = (total - x["reward"]) / (k - 1)
                    require(x["greedy"] is None, "RLOO cannot use greedy reward")
                else:
                    target = group[0]["baseline_reward"]
                    require(x["greedy"] == group[0]["greedy"], "inconsistent greedy baseline")
                require(abs(x["baseline_reward"] - target) < 2e-6 and
                        abs(x["advantage"] - (x["reward"] - target)) < 2e-6, "incorrect baseline or advantage")
    require(len(seen) == 300*16 and (order is None or order == seen), "training order or length mismatch")
    return first, seen


def metrics(folder, step, ids, protocol):
    if step == 0:
        metric_file, predictions = "best_validation.json", "best_validation_predictions.jsonl"
    elif (folder / f"validation-{step}.json").exists():
        metric_file, predictions = f"validation-{step}.json", f"predictions-{step}.jsonl"
    elif step == 300:
        metric_file, predictions = "validation.json", "validation_predictions.jsonl"
    else:
        metric_file, predictions = "best_validation.json", "best_validation_predictions.jsonl"
        if read(folder / metric_file)["step"] != step:
            return None  # Legacy controls kept only best and last predictions.
    text = read(folder / metric_file)["text"]
    rows = list(lines(folder / predictions))
    require(text["protocol"] == protocol and not text["missing"] and not text["prediction_extras"]
            and len(rows) == text["samples"] == len(ids) and sorted(r["id"] for r in rows) == ids
            and sorted(text["per_sample"]) == ids, f"unpaired reference or prediction in {folder}")
    vector = np.array([text["per_sample"][i]["CIDEr-D"] for i in ids])
    require(abs(vector.mean() - text["scores"]["CIDEr-D"]) < 1e-7, "CIDEr mean differs from corpus score")
    info = dict(text["scores"], repeated=sum(repeated_trigram(r["caption"]) for r in rows),
                truncated=sum(r["truncated"] for r in rows), failed=sum(r["status"] != "ok" for r in rows))
    return info, vector


def paired_intervals(vectors, pairs):
    deltas = np.stack([vectors[right] - vectors[left] for left, right in pairs], axis=1)
    rng = np.random.default_rng(42)
    n = len(deltas)
    # Resample whole images jointly. Keep the reference document frequencies fixed.
    boot = []
    for _ in range(50):
        idx = rng.integers(n, size=(100, n)) + n*np.arange(100)[:, None]
        counts = np.bincount(idx.ravel(), minlength=idx.size).reshape(100, n)
        boot.append(counts @ deltas / n)
    lo, hi = np.quantile(np.concatenate(boot), [.025, .975], axis=0)
    return [dict(reference=a, candidate=b, delta=float(d.mean()), lo95=float(l), hi95=float(h),
                 wins=int((d > 1e-8).sum()), losses=int((d < -1e-8).sum()))
            for (a, b), d, l, h in zip(pairs, deltas.T, lo, hi, strict=True)]


def compare(previous, out):
    start = previous / "visual/b"
    old = previous / "paired"
    old_run = read(old / "scst/run.json")
    base = read(start / "best_validation.json")["text"]
    ids = sorted(base["per_sample"])
    require(len(ids) == 1993 and sha256(start / "best.pt") == old_run["input_hashes"]["initial_checkpoint"]
            and sha256(old / "df.json") == old_run["df_cache_sha256"], "unexpected source or validation data")
    weights = read(out / "calibration/calibration.json")["weights"]
    controls = {"ce": old / "ce_continue", "scst1": old / "scst"}
    names = ("scst4", "rloo4", "scst4_matched", "rloo4_matched")
    folders = {**controls, **{name: out / name for name in names}}
    info, vector = metrics(start, 0, ids, base["protocol"])
    vectors, scores = {"B": vector}, {"B": info}
    summary, first4, order = {}, None, None
    for name, folder in folders.items():
        run = read(folder / "run.json")
        cfg = run["train_config"]
        expected = dict(old_run["train_config"])
        expected.setdefault("samples_per_image", 1)
        if name == "ce":
            expected.update(method="ce_continue", scst_weight=0.)
        elif name in names:
            expected.update(method="rloo" if name.startswith("rloo") else "scst", samples_per_image=4)
            if name.endswith("_matched"):
                expected["scst_weight"] = weights[name.split("_")[0]]
        require({"samples_per_image": 1, **cfg} == expected and run["input_hashes"] == old_run["input_hashes"]
                and run["vocab"] == old_run["vocab"] and run["generation_config"] == old_run["generation_config"],
                f"unexpected configuration for {name}")
        if name != "ce":
            require(run["df_cache_sha256"] == old_run["df_cache_sha256"], "DF mismatch")
            first, order = check_rewards(folder, cfg["method"], expected["samples_per_image"], order)
            if name == "scst1":
                first1 = first
            else:
                require(first["loss_parts_batch_mean"]["ce"] == first1["loss_parts_batch_mean"]["ce"],
                        "first CE loss mismatch")
                samples = [(x["id"], x["sample"], x["reward"]) for x in first["rewards"]]
                if first4 is None:
                    first4 = samples
                require(samples == first4, "first sample mismatch")
        epochs = list(lines(folder / "epochs.jsonl"))
        require([e["update"] for e in epochs] == [100, 200, 300], "incomplete run")
        summary[name] = dict(weight=cfg["scst_weight"], best=read(folder / "best_validation.json")["step"],
                             seconds=sum(e["seconds"] for e in epochs),
                             peak_bytes=max(e["cuda_train_peak_bytes"] for e in epochs),
                             cider={e["update"]: e["selection"] for e in epochs})
        for e in epochs:
            step = e["update"]
            result = metrics(folder, step, ids, base["protocol"])
            if result is None:
                continue
            key = f"{name}@{step}"
            scores[key], vectors[key] = result
            require(abs(scores[key]["CIDEr-D"] - e["selection"]) < 1e-7, f"metric mismatch {key}")
    pairs = []
    for step in [100, 200, 300]:
        suffix = f"@{step}"
        for arm in names:
            for ref in ["B", "ce"+suffix, "scst1"+suffix]:
                if ref in vectors:
                    pairs.append((ref, arm+suffix))
        pairs += [(a+suffix, b+suffix) for a, b in [("scst4", "rloo4"), ("scst4_matched", "rloo4_matched"),
                                                  ("scst4", "scst4_matched"), ("rloo4", "rloo4_matched")]]
    for arm in names:
        pair = (f"scst1@{summary['scst1']['best']}", f"{arm}@{summary[arm]['best']}")
        if pair not in pairs:
            pairs.append(pair)
    intervals = paired_intervals(vectors, pairs)
    report = dict(split="validation", n=len(ids), seed=42, bootstrap=5000, unique_training_images=len(set(order)),
                  hashes=old_run["input_hashes"], df=old_run["df_cache_sha256"], runs=summary,
                  scores=scores, comparisons=intervals)
    write_json(out / "comparison.json", report)
    for key, data in [("paired-deltas", intervals), ("metrics", [dict(model=k, **v) for k, v in scores.items()])]:
        with (out / (key + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    return report

def markdown(report):
    rows = report["runs"]
    scores = report["scores"]
    b = scores["B"]["CIDEr-D"]
    labels = {"ce": "CE 续训", "scst1": "单采样 SCST", "scst4": "多采样 SCST",
              "rloo4": "RLOO", "scst4_matched": "多采样 SCST（校准）", "rloo4_matched": "RLOO（校准）"}
    text = ["# FoodLens B 多采样强化学习对照", "",
            f"共 {report['n']:,} 张验证图，训练种子 42。起始 B 取第 26 轮，CIDEr-D 为 {b:.5f}。"
            "各组从同一检查点续训 300 步。固定权重组用于直接比较方法，校准组用于检查权重敏感性。", "",
            "| 训练方法 | RL 权重 | 100 步 | 200 步 | 300 步 | 最佳步 | 最佳分较起始 B |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in rows.items():
        c = row["cider"]
        text.append(f"| {labels[name]} | {row['weight']:.5f} | {c[100]:.5f} | {c[200]:.5f} | "
                    f"{c[300]:.5f} | {row['best']} | {max(c.values())-b:+.5f} |")
    text.extend(["", "## 同步数下的 CIDEr-D 配对差值", "",
                 "差值为候选减基线。按图片 ID 配对抽样 5,000 次，固定参考文档频率，括号内为 95% 区间。"
                 "区间仅反映本次验证图片抽样波动，未包含跨种子波动、选模或多重比较的影响。"
                 "上一轮只保存了第 200、300 步的逐图结果。", ""])
    comparisons = {(x["reference"], x["candidate"]): x for x in report["comparisons"]}
    text.extend(["### 各自验证最佳步与单采样 SCST 最佳步比较", "",
                 "各自从三个检查点中选优，属于探索性比较。", "",
                 "| 候选 | 步数 | 相对起始 B | 相对单采样 SCST 最佳步 |", "|---|---:|---|---|"])
    for arm in list(rows)[2:]:
        step = rows[arm]["best"]
        cells = []
        for left in ("B", f"scst1@{rows['scst1']['best']}"):
            p = comparisons[left, f"{arm}@{step}"]
            cells.append(f"{p['delta']:+.5f} [{p['lo95']:+.5f}, {p['hi95']:+.5f}]")
        text.append(f"| {labels[arm]} | {step} | " + " | ".join(cells) + " |")
    text.append("")
    for step in (300, 200):
        suffix = f"@{step}"
        text.extend([f"### 第 {step} 步", "", "| 候选 | 相对起始 B | 相对 CE | 相对单采样 SCST |", "|---|---|---|---|"])
        for arm in list(rows)[2:]:
            cells = []
            for left in ("B", "ce"+suffix, "scst1"+suffix):
                p = comparisons[left, arm+suffix]
                cells.append(f"{p['delta']:+.5f} [{p['lo95']:+.5f}, {p['hi95']:+.5f}]")
            text.append(f"| {labels[arm]} | " + " | ".join(cells) + " |")
        text.append("")
    text.extend(["## 四项指标和生成质量", "",
                 "重复指描述中出现重复的连续三个词或标点。重复、截断、失败均按图片计数。", "",
                 "| 方法 | 步数 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | 重复 | 截断 | 失败 |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for key, s in scores.items():
        name, _, step = key.partition("@")
        text.append(f"| {labels.get(name, name)} | {step or '0'} | {s['BLEU-4']:.5f} | {s['METEOR']:.5f} | "
                    f"{s['ROUGE-L']:.5f} | {s['CIDEr-D']:.5f} | {s['repeated']} | {s['truncated']} | {s['failed']} |")
    text.extend(["", "## 训练成本及复核", "",
                 "各组每步 16 张，累计 4,800 次图像呈现。单采样 SCST 每张图采样一条，另算贪心基线。"
                 "多采样 SCST 和 RLOO 每张图采样四条，前者另算贪心基线，后者使用同图其余三条的平均奖励。"
                 f"奖励日志中有 {report['unique_training_images']:,} 个不同训练 ID。"
                 "各实验共享 GPU，实际耗时含验证和资源竞争，不能作为独占设备测速。", "",
                 "| 方法 | 三轮累计秒数 | 训练峰值显存 GiB |", "|---|---:|---:|"])
    for name, row in rows.items():
        text.append(f"| {labels[name]} | {row['seconds']:.1f} | {row['peak_bytes'] / 2**30:.2f} |")
    text.extend(["", "训练集校准取起始模型前 16 批，令各方法加权 RL 与 CE 梯度范数比的中位数"
                 "等于单采样 SCST 在权重 0.02 时的值。未用验证分数拟合权重。"
                 "所有结果均为单种子验证结果，未评测 Test。", "",
                 "完整数据见 [逐组指标](metrics.csv)、[配对分差](paired-deltas.csv)、"
                 "[校准记录](calibration/calibration.json) 和 [机器可读汇总](comparison.json)。"])
    return "\n".join(text) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.previous, args.out)
    (args.out / "comparison.md").write_text(markdown(result), encoding="utf-8")
