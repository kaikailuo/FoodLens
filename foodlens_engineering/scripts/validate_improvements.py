"""Run a single validation-only stage on a GPU, never evaluate the Test split."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from foodlens.runtime import write_json, write_jsonl
from scripts.replay_validation import ARMS, METRICS, read


def plan(stage, data, archive, out, clip, visual):
    cli = [sys.executable, "-m", "foodlens.cli"]
    combine = [sys.executable, "-m", "scripts.ensemble"]
    manifest = data/"caption_manifest.jsonl"
    val = data/"annotations/val.jsonl"
    rgb = out/"rgb.jsonl"
    old = archive/"required-20261125-accelerated"
    commands = []

    def train(name, config, *extra):
        commands.append([*cli, "train", "--data-root", data, "--out", out/name, "--config",
                         f"configs/train_{config}.json", *extra])

    def cap_score(name, path):
        commands.append([*cli, "evaluate-caption", "--manifest", manifest, "--split", "val",
                         "--predictions", path, "--out", out/f"{name}.json"])

    if stage == "visual":
        for family in ("b", "a"):
            train(family, f"caption_{family}_visual", "--manifest", manifest)
        train("hybrid", "hybrid_visual", "--train-annotations", data/"annotations/train.jsonl",
              "--val-annotations", val, "--initialize", out/"b/best.pt")
    elif stage == "paired":
        if not visual:
            raise ValueError("specify --visual pointing to a completed visual stage")
        commands.append([*cli, "build-df", "--manifest", manifest, "--out", out/"df.json"])
        for method in ("ce_continue", "scst"):
            extra = ["--df-cache", out/"df.json"] if method == "scst" else []
            train(method, f"paired_b_{method}", "--manifest", manifest, "--initialize",
                  visual/"b/best.pt", *extra)
    elif stage == "caption":
        root = archive/"scst-reward-screen-v1"
        weights = [old/"caption-b/best.pt", *(root/k/"checkpoint-100.pt" for k in ARMS)]
        files = []
        for i, path in enumerate(weights):
            files.append(out/f"source-{i}.jsonl")
            commands.append([*cli, "predict", "--checkpoint", path, "--manifest", rgb,
                             "--data-root", data, "--device", "cuda", "--out", files[-1]])
        commands.append([*combine, "caption", "--manifest", rgb, "--sources", *files, "--clip", clip,
                         "--data-root", data, "--out", out/"ranked"])
        cap_score("baseline", files[0])
        cap_score("ensemble", out/"ranked/predictions.jsonl")
        commands.append([sys.executable, "-m", "scripts.caption_remainder", "--manifest", manifest,
                         "--subset", archive/"b-scst-screen-v1/validation_subset.jsonl",
                         "--baseline", files[0], "--ranked", out/"ranked/predictions.jsonl",
                         "--out", out/"remaining-1481.json"])
    elif stage == "nutrition":
        matrix = archive/"prompt-lora-stage4/run-20261201T173528Z"
        adapters = [old/"qwen-lora/trainer", matrix/"l1/trainer"]
        files = []
        for j, adapter in enumerate(adapters):
            for k, prompt in enumerate(("P0", "P2-Completion")):
                files.append(out/f"{'CDEF'[2*j+k]}.jsonl")
                commands.append([*cli, "qwen-predict", "--manifest", rgb, "--split", "val",
                                 "--qwen-config", out/"qwen.json", "--adapter", adapter/"best.json",
                                 "--prompt-id", prompt, "--data-root", data, "--out", files[-1]])
        files.append(out/"hybrid.jsonl")
        commands.append([*cli, "predict", "--device", "cuda", "--manifest", rgb, "--data-root", data,
                         "--checkpoint", old/"hybrid-transfer/last.pt", "--out", files[-1]])
        commands.append([*combine, "nutrition", "--manifest", rgb, "--sources", *files, "--out", out/"adaptive"])
        for name, path in [("F", files[3]), ("hybrid", files[4]), ("ensemble", out/"adaptive/predictions.jsonl")]:
            commands.append([*cli, "evaluate", "--annotations", val, "--predictions", path,
                             "--text-metrics", *METRICS, "--out", out/f"{name}.json"])
    elif stage == "judge":
        commands.append([sys.executable, "-m", "scripts.judge_validation", "--archive", archive,
                         "--out", out/"sample"])
        candidates = out/"sample/blind/candidates.jsonl"
        commands.append([*cli, "judge-run", "--config", out/"judge.json", "--candidates", candidates,
                         "--data-root", data, "--out", out/"scores.jsonl"])
        commands.append([*cli, "judge-analyze", "--candidates", candidates, "--judge", out/"scores.jsonl",
                         "--traditional", out/"sample/traditional.jsonl", "--out", out/"agreement.json"])
    else:
        raise ValueError("unknown validation stage")
    return [[str(arg) for arg in cmd] for cmd in commands]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["visual", "paired", "caption", "nutrition", "judge"])
    parser.add_argument("--data-root", type=Path, default=Path("../data"))
    parser.add_argument("--archive", type=Path, default=Path("artifacts"))
    parser.add_argument("--clip", type=Path, default=Path("../../models/clip-vit-base-patch32"))
    parser.add_argument("--visual", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    stage, data, archive, out = args.stage, args.data_root, args.archive, args.out
    commands = plan(stage, data, archive, out, args.clip, args.visual)
    for cmd in commands:
        print(shlex.join(cmd), flush=True)
    if not args.execute:
        return
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/"commands.json", commands)
    if stage in {"caption", "nutrition"}:
        is_cap = stage == "caption"
        filename = "caption_manifest.jsonl" if is_cap else "annotations/val.jsonl"
        with (data/filename).open(encoding="utf-8") as stream:
            rows = [{"id": r["id" if is_cap else "dish_id"], "image": r["image"]}
                    for r in map(json.loads, stream) if r["split"] == "val"]
        if len(rows) != (1993 if is_cap else 414) or len(set(r["id"] for r in rows)) != len(rows):
            raise ValueError("invalid validation population")
        write_jsonl(out/"rgb.jsonl", rows)
    if stage in {"nutrition", "judge"}:
        checkpoint = archive/"required-20261125-accelerated/qwen-lora/trainer/checkpoint-441"
        qwen = read(checkpoint/"protocol.json")["qwen_config"]
        write_json(out/"qwen.json", qwen)
        write_json(out/"judge.json", {"backend": "local", "qwen_config": str(out/"qwen.json")})
    for index, cmd in enumerate(commands):
        write_json(out/"status.json", {"state": "running", "step": index + 1})
        with (out/f"step-{index+1}.log").open("x") as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            write_json(out/"status.json", {"state": "failed", "step": index + 1})
            result.check_returncode()
    write_json(out/"status.json", {"state": "completed", "steps": len(commands)})


if __name__ == "__main__":
    main()
