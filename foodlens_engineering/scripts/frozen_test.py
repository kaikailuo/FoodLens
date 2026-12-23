"""Lock the selected RGB system and run its unchanged image-only source models on Test."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import time

import torch
from torch.utils.data import DataLoader

from foodlens.data import RGBManifestDataset, read_jsonl, safe_image_path
from foodlens.runtime import write_json, write_jsonl
from scripts.ensemble import indexed, sha
from scripts.rgb_features import FILES, SPECS, extract, load_encoder


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source_files():
    return sorted([*Path("scripts").glob("*.py"), *Path("foodlens").rglob("*.py"),
                   *Path("configs/rgb").glob("*.json")])


def freeze(args):
    from foodlens.extensions import get_nutrition_prompt
    x, prior, root, data = args.validation, args.previous, args.out, args.data
    root.mkdir(parents=True, exist_ok=False)
    (root/"rgb").mkdir()
    checksums = read(x/"checksums.json")
    require(checksums["code"].startswith("5f4f319"), "wrong validation snapshot")
    files = {}

    def pin(path, expected=None):
        digest = sha(path)
        if expected is not None:
            require(digest == expected, f"unexpected content at {path}")
        files[str(path.absolute())] = digest

    for name, digest in checksums["checksums"].items():
        if name.endswith(".pt") or name in ("cap-text/probe/protocol.json",
                "saved-features/protocol.json", "saved-large/protocol.json", "locked-rgb/input_hashes.json",
                "nut-multi/protocol.json", "cap-mix-rl/rank/protocol.json"):
            pin(x/name, digest)
    rgb_train = x/"locked-rgb"
    pin(rgb_train/"training/caption.jsonl", read(rgb_train/"input_hashes.json")["caption_train"])
    pin(rgb_train/"caption-train.jsonl")
    probe = read(x/"cap-text/probe/protocol.json")
    for name, digest in probe["features"].items():
        if name.endswith("-train.pt"):
            pin(x/"features"/name, digest)
    encoders = dict(clip=args.models/"clip-vit-base-patch32",
                    dinov2=args.models/"dinov2-large-47b73eef",
                    siglip2=args.models/"siglip2-so400m-patch14-384-e8e48729")
    for kind, directory in encoders.items():
        pin(directory/SPECS[kind]["file"], SPECS[kind]["sha256"])
        for key, digest in FILES[kind].items():
            pin(directory/key, digest)
    pin(prior/"visual/hybrid/best.pt")
    pin(prior/"nutrition/qwen.json")
    pin(prior/"judge/judge.json")
    pin(prior/"judge/qwen.json")
    cfg = read(prior/"nutrition/qwen.json")
    for path in sorted(Path(cfg["model_id"]).iterdir()):
        if path.is_file() and path.suffix in {".safetensors", ".json", ".txt"}:
            pin(path)
    frozen_sources = read(x/"saved-features/protocol.json")["sources"]
    require(frozen_sources == read(x/"saved-large/protocol.json")["sources"], "source sets differ")
    pin(prior/"visual/hybrid/best_validation_predictions.jsonl", frozen_sources[-1])
    qwen = {}
    for j, key in enumerate("CDEF"):
        proto = prior/"nutrition"/f"{key}.jsonl.protocol.json"
        pin(proto)
        meta = read(proto)
        pin(prior/"nutrition"/f"{key}.jsonl", frozen_sources[j])
        adapter = Path(meta["adapter_path"])
        pin(adapter/"adapter_model.safetensors", meta["adapter_sha256"])
        for name in ("protocol.json", "adapter_config.json"):
            pin(adapter/name)
        require(meta["prompt_text"] == get_nutrition_prompt(meta["prompt_id"])
                and cfg == meta["qwen_config"] and meta["batch_size"] == 16, "Qwen recipe changed")
        qwen[key] = dict(adapter=str(adapter), prompt=meta["prompt_id"], batch=16)
    sources = read(data/"sources.json")
    pin(data/"sources.json")
    pin(data/"caption_manifest.jsonl", sources["food500_manifest"]["sha256"])
    nutrition = next(x for x in sources["nutrition"]["splits"] if x["path"] == "annotations/test.jsonl")
    pin(data/nutrition["path"], nutrition["sha256"])
    # The pre-existing RGB manifests carry no reference answers. Check order and
    # membership against the locked split, using only identity and image paths.
    specs = [("caption", args.caption_manifest, data/"caption_manifest.jsonl", "id", 4938),
             ("nutrition", args.meal_manifest, data/nutrition["path"], "dish_id", 506)]
    for task, rgb, original, field, n in specs:
        rows = indexed(rgb)
        expected = {r[field]: r["image"] for r in read_jsonl(original) if r["split"] == "test"}
        require(len(rows) == len(expected) == n and
                all(row == {"id": k, "image": expected.get(k)} for k, row in rows.items()),
                f"wrong {task} population")
        require(not any(k in rows for k in indexed(rgb_train/f"{task}-train.jsonl")), "train overlap")
        require(not any(k in rows for k in indexed(rgb_train/f"{task}-val.jsonl")), "validation overlap")
        require(all(safe_image_path(data, v["image"]).is_file() for v in rows.values()), "missing image")
        dest = root/"rgb"/f"{task}-test.jsonl"
        shutil.copyfile(rgb, dest)
        pin(dest, sha(rgb))
    excluded = args.meal_manifest.parent/"excluded_diagnostic_ids.json"
    pin(excluded)
    ids = read(excluded)["excluded_ids"]
    require(len(set(ids)) == 12 and set(ids) < set(indexed(args.meal_manifest)), "invalid diagnostic set")
    plan = dict(validation_code=checksums["code"], time_utc=datetime.now(timezone.utc).isoformat(),
                code=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                runner_files={str(p): sha(p) for p in source_files()}, inputs=files,
                validation=str(x), previous=str(prior), data=str(data), qwen=qwen,
                encoders={k: str(p) for k, p in encoders.items()}, split="test",
                caption=dict(n=4938, beams=5, rank="similarity", threshold=.30,
                             models=["continue-scst/final.pt", "dual-scst/final.pt"]),
                nutrition=dict(n=506, excluded_diagnostic_ids=ids, mode="inclusive", threshold=.25,
                               vote_weight=.12, total_shares=[1.]*5, grids=[4, 8], seeds=[42, 123, 777]),
                judge=dict(count=60, seed=42, backend="local", reference_free=True))
    write_json(root/"freeze.json", plan)
    (root/"freeze.sha256").write_text(sha(root/"freeze.json")+"\n")
    print("locked", sha(root/"freeze.json"), len(files), "inputs")


def load_lock(root):
    require(sha(root/"freeze.json") == (root/"freeze.sha256").read_text().strip(), "lock changed")
    plan = read(root/"freeze.json")
    for path, expected in plan["runner_files"].items():
        require(sha(path) == expected, f"runner changed after freeze: {path}")
    for name in ("caption", "nutrition"):
        p = root/"rgb"/f"{name}-test.jsonl"
        require(sha(p) == plan["inputs"][str(p.absolute())], "changed Test manifest")
    return plan


def verify_inputs(plan):
    for name, expected in plan["inputs"].items():
        require(sha(name) == expected, f"frozen input changed: {name}")


def run_qwen(root, plan, keys):
    from foodlens.extensions import get_nutrition_prompt
    from foodlens.qwen import QwenDataset, generate_qwen, parse_qwen_prediction
    from foodlens.qwen_training import load_adapter, load_qwen, load_qwen_config, seed_everything
    cfg = load_qwen_config(Path(plan["previous"])/"nutrition/qwen.json")
    ds = QwenDataset(root/"rgb/nutrition-test.jsonl", Path(plan["data"]), inference=True)
    seed_everything(cfg.seed)
    model, processor = load_qwen(cfg)
    adapter = plan["qwen"][keys[0]]["adapter"]
    model = load_adapter(model, Path(adapter), cfg, processor)
    eos = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")

    def decode(idx, prompt):
        try:
            result = generate_qwen(model, processor, [ds[i]["image"] for i in idx], cfg, instruction=prompt)
            require(len(result) == len(idx), "generation count")
            for v in result:
                tokens = v["raw_token_ids"]
                if eos in tokens:
                    v["raw_token_ids"] = tokens[:tokens.index(eos)+1]
            return [parse_qwen_prediction(v) for v in result]
        except (ValueError, RuntimeError, OSError) as exc:
            reason = type(exc).__name__
            print("batch issue", reason, idx[0], len(idx), flush=True)
        if len(idx) == 1:
            return [dict(status="inference_failed", raw="", error_type=reason, truncated=False)]
        torch.cuda.empty_cache()
        mid = len(idx)//2
        return decode(idx[:mid], prompt)+decode(idx[mid:], prompt)

    for key in keys:
        source = plan["qwen"][key]
        require(source["adapter"] == adapter, "mixed adapter run")
        seed_everything(cfg.seed)
        prompt = get_nutrition_prompt(source["prompt"])
        batch = source["batch"]
        status = Counter()
        start = time.monotonic()
        dest = root/f"{key}.jsonl"
        with dest.open("x", encoding="utf8") as stream:
            for i in range(0, len(ds), batch):
                idx = list(range(i, min(len(ds), i+batch)))
                for j, p in zip(idx, decode(idx, prompt), strict=True):
                    stream.write(json.dumps(dict(id=ds.rows[j]["id"], **p), ensure_ascii=False, allow_nan=False)+"\n")
                    status[p["status"]] += 1
                stream.flush()
                print(key, idx[-1]+1, round(time.monotonic()-start, 2), dict(status), flush=True)
                require(status["inference_failed"] < idx[-1]+1, "all generations failed")
        write_json(root/f"{key}.done.json", dict(sha256=sha(dest), statuses=dict(status), samples=len(ds),
                   seconds=time.monotonic()-start, freeze=sha(root/"freeze.json")))


@torch.inference_mode()
def hybrid(root, plan):
    from foodlens.decode import GenerationConfig, predict_hybrid
    from foodlens.training import restore_model
    from foodlens.runtime import runtime
    device, _ = runtime("cuda")
    model, vocab, ck = restore_model(Path(plan["previous"])/"visual/hybrid/best.pt", device)
    model.eval()
    cfg = GenerationConfig(**ck["metadata"]["generation_config"])
    ds = RGBManifestDataset(root/"rgb/nutrition-test.jsonl", Path(plan["data"]))
    rows = []
    for batch in DataLoader(ds, batch_size=16, num_workers=2):
        pred = predict_hybrid(model, batch["image"].to(device), vocab, cfg)
        rows.extend(dict(id=k, **v) for k, v in zip(batch["id"], pred, strict=True))
    dest = root/"hybrid.jsonl"
    require(not dest.exists(), "previous Hybrid predictions exist")
    write_jsonl(dest, rows)
    write_json(root/"hybrid.done.json", dict(sha256=sha(dest), samples=len(rows), freeze=sha(root/"freeze.json")))


def visual(root, plan, scratch):
    device = torch.device("cuda")
    for kind, batch, grid_batch in (("clip", 96, None), ("dinov2", 24, 32), ("siglip2", 24, 40)):
        folder = Path(plan["encoders"][kind])
        model = load_encoder(kind, folder, device)
        jobs = [("features", "caption", batch, 4), ("features", "nutrition", batch, 4)]
        if grid_batch:
            jobs += [("grid", "caption", grid_batch, 4), ("large", "nutrition", 24, 8)]
        for area, task, bs, grid in jobs:
            (scratch/area).mkdir(exist_ok=True, parents=True)
            stem = f"{task}-test"
            dest = scratch/area/f"{kind}-{stem}.pt"
            extract(model, kind, folder, root/"rgb"/f"{stem}.jsonl", Path(plan["data"]), task,
                    dest, bs, device, area == "grid", grid)
        del model
        torch.cuda.empty_cache()
    files = {str(p.relative_to(scratch)): sha(p) for p in sorted(scratch.glob("*/*.pt"))}
    require(len(files) == 10, "missing feature files")
    write_json(root/"features.json", files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("freeze", "verify", "CD", "EF", "hybrid", "visual"))
    p.add_argument("--out", type=Path, required=True)
    for opt in ("validation", "previous", "data", "models", "caption-manifest", "meal-manifest", "scratch"):
        p.add_argument("--"+opt, type=Path)
    args = p.parse_args()
    args.out = args.out.absolute()
    if args.step == "freeze":
        freeze(args)
    else:
        plan = load_lock(args.out)
        if args.step == "verify":
            verify_inputs(plan)
        elif args.step == "visual":
            visual(args.out, plan, args.scratch)
        elif args.step == "hybrid":
            hybrid(args.out, plan)
        else:
            run_qwen(args.out, plan, args.step)
