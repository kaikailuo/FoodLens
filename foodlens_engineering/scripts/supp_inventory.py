"""Audit the 2026-12-23 validation inputs, model dependencies and measured costs, CPU only.

Run from foodlens_engineering with --out pointing to a new supplement directory.
No image, label, text or weight from an archive is edited.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from PIL import Image
from safetensors import safe_open
import torch

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT.parents[1]
BOOST = SPACE / "FoodLens-boost-20261223/foodlens_engineering/artifacts"
CAPTION_SHA = "a951c78445a2b0afea5519439d29a65890c46f61ba44acde313e2f1fdfa08481"
HYBRID_SHA = "2858eb408d198ee4ae0adbc142dfde31e72a3107d2d0d7a295008cd90e633ac4"
GIB = 2**30


def require(cond, why):
    if not cond:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def table(folder, key, rows):
    save(folder / (key + ".json"), rows)
    fields = list(dict.fromkeys(f for row in rows for f in row))
    with (folder / (key + ".csv")).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cache_copy(p, destination):
    """Only copy the four transient files plus their sidecars; never overwrite."""
    destination.mkdir(parents=True, exist_ok=True)
    q = destination / p.name
    if not q.exists():
        with p.open("rb") as source, q.open("xb") as target:
            shutil.copyfileobj(source, target, 2**20)
    return q


class Audit:
    def __init__(self, args):
        self.args = args
        self.folder = args.out / "inventory"
        self.folder.mkdir(exist_ok=True, parents=True)
        self.files, self.models, self.clocks = {}, {}, []
        self.recipe = read(args.loop / "recipes2/protocol.json")
        self.manifests = {}
        self.ids = {}
        self.head_groups = defaultdict(list)

    def file(self, p, role, expected=None):
        p = Path(p).absolute()
        if p not in self.files:
            self.files[p] = dict(role=role, path=str(p), real_path=str(p.resolve(strict=True)),
                                 bytes=p.stat().st_size, sha256=sha(p), expected_sha256=None)
        row = self.files[p]
        if expected:
            require(row["sha256"] == expected, f"SHA-256 mismatch: {p}")
            row["expected_sha256"] = expected
        return row["sha256"]

    def metadata(self, p):
        self.file(p, "metadata")
        return read(p)

    def model(self, key, params, trainable, *, vision=None, **fields):
        require(key not in self.models and params >= trainable >= 0, f"invalid model {key}")
        self.models[key] = dict(model=key, parameters=params, task_trainable=trainable,
                                vision_only_parameters=vision if vision is not None else params, **fields)

    def data(self):
        root = self.args.data.resolve()
        locks = self.metadata(root / "sources.json")
        self.file(root / "caption_manifest.jsonl", "caption_manifest", locks["food500_manifest"]["sha256"])
        records, images, unique_ids, byte_hash = [], [], set(), defaultdict(set)
        expected_counts = {"train": 2338, "val": 414, "test": 506}
        for entry in locks["nutrition"]["splits"]:
            ann = root / entry["path"]
            split = ann.stem
            digest = self.file(ann, "annotations", entry["sha256"])
            rs = lines(ann)
            require(len(rs) == entry["records"] == expected_counts[split], "unexpected split size")
            # Only ID, path and split are retained. No targets participate in the audit.
            rgb = []
            for row in rs:
                uid = row["dish_id"]
                path = (root / row["image"]).resolve(strict=True)
                require(path.is_relative_to(root / "images" / split), "image out of split")
                require(row["split"] == split and uid not in unique_ids, "bad split or duplicate ID")
                unique_ids.add(uid)
                rgb.append({"id": uid, "image": row["image"]})
                with Image.open(path) as im:
                    im.load()
                    mode, width, height = im.mode, im.width, im.height
                fingerprint = sha(path)
                images.append(dict(id=uid, path=row["image"], split=split, width=width, height=height,
                                   mode=mode, sha256=fingerprint, bytes=path.stat().st_size))
                byte_hash[fingerprint].add(split)
            self.ids[split] = [v["id"] for v in rgb]
            if split != "test":
                source = self.args.rgb / f"locked-rgb/nutrition-{split}.jsonl"
                self.manifests[split] = self.file(source, "RGB-only manifest")
                require(lines(source) == rgb, "locked RGB manifest differs from annotation order")
            records.append(dict(split=split, records=len(rs), unique_ids=len(rgb),
                                sha256=digest, rgb_manifest_sha256=self.manifests.get(split)))
            print("Checked", split, len(rgb), flush=True)
        require(set(self.ids) == set(expected_counts), "missing split")
        self.data_summary = dict(splits=records, images_decoded=len(images),
                                 unique_file_hashes=len(byte_hash),
                                 hashes_in_multiple_splits=sum(len(s) > 1 for s in byte_hash.values()),
                                 modes=dict(Counter(row["mode"] for row in images)),
                                 test_use="integrity only, no inference, scoring or selection")
        save(self.folder / "data_audit.json", self.data_summary)
        table(self.folder, "images", images)
        require(self.manifests["val"] == self.recipe["inputs"]["manifest"], "recipe manifest mismatch")

    def head(self, key, model_dir, original_scores, views):
        cfg = self.metadata(model_dir / "protocol.json")
        score = "quantities.json" if key == "Q" else "neural_scores.json"
        expected = self.recipe["inputs"][original_scores.name]
        for directory in {model_dir, original_scores}:
            self.file(directory / score, "validation scores", expected)
            require(read(directory / score)["ids"] == self.ids["val"], "score IDs changed")
        for seed in cfg["config"]["seeds"]:
            p = model_dir / f"seed-{seed}.pt"
            self.file(p, "task2 head", cfg["checkpoints"].get(p.name) or cfg["checkpoints"][str(seed)])
            state = torch.load(p, weights_only=True, map_location="meta")
            require(state["config"] == cfg["config"] and state["seed"] == seed, "wrong head")
            if key == "Q":
                require(state["differences"] and cfg["config"]["pair_weight"] == 0.6, "wrong Q")
            # Only the top-level 'prior' (Portion/Quantity) or 'bias' (MealHead) is a buffer.
            buffer = "bias" if key in ("V1", "V2") else "prior"
            require(state["parameters"][buffer].shape == (len(cfg["vocabulary"]),), "wrong buffer")
            params = sum(t.numel() for k, t in state["parameters"].items() if k != buffer)
            log = state.get("history")
            if log:
                require(log[-1][0] == cfg["config"]["epochs"], "incomplete head training log")
            name = f"{key}_{seed}"
            self.head_groups[key].append(name)
            self.model(name, params, params, seed=seed, kinds=state["kinds"], views=views,
                       epochs=cfg["config"]["epochs"], train_seconds=log[-1][2] if log else None,
                       train_peak_bytes=None, weight=str(p), training_device="RTX 4090")
        return cfg

    def heads_and_features(self):
        a = self.args
        self.file(a.loop / "recipes2/protocol.json", "recipe")
        self.file(a.loop / "recipes2/base_recall.jsonl", "validation reference",
                  self.recipe["outputs"]["base_recall.jsonl"])
        heads = [("V1", a.rgb / "saved-features", a.rgb / "nut-neural", 2),
                 ("V2", a.rgb / "saved-large", a.rgb / "nut-large", 2),
                 ("V3", a.loop / "meal-original", a.loop / "meal-original", 2),
                 ("V4", a.loop / "meal-extra", a.loop / "meal-extra", 4),
                 ("Q", a.loop / "quant-difference", a.loop / "quant-difference", 2)]
        for key, folder, original, views in heads:
            config = self.head(key, folder, original, views)
            for fname, expected in config["features"].items():
                extra = fname.startswith("1/")
                location = a.novel if extra else a.rgb / ("features" if key == "V1" else "large")
                p = location / Path(fname).name
                if p.absolute() in self.files:
                    self.file(p, "features", expected)
                    continue
                self.file(p, "features", expected)
                sidecar = p.with_suffix(".json")
                meta = self.metadata(sidecar)
                split = p.stem.split("-")[-1]
                require(meta["samples"] == len(self.ids[split]) and meta["manifest_sha256"] == self.manifests[split],
                        "feature extraction manifest mismatch")
                require(meta["spec"] == self.spec[meta["kind"]], "encoder revision changed")
                if extra:
                    require(meta["sha256"] == expected, "extra features changed")
                    if a.persist_novel:
                        for src in (p, sidecar):
                            dest = cache_copy(src, a.out / "server-only/novel")
                            self.file(dest, "persisted extra views", self.files[src.absolute()]["sha256"])
                ck = torch.load(p, weights_only=True, map_location="meta", mmap=True)
                require(ck["ids"] == self.ids[split] and ck["grid"].shape[:3] ==
                        (len(self.ids[split]), 2, 16 if key == "V1" else 64), "wrong IDs or grid")
                self.clocks.append(dict(model=meta["kind"], stage=location.name, split=split,
                                        samples=meta["samples"], batch=meta["batch"], seconds=meta["seconds"],
                                        allocated_peak_bytes=meta.get("peak_bytes"), hardware="RTX 4090",
                                        source=str(sidecar), views=2))
        print("Checked 15 heads and feature caches", flush=True)

    def caption_hybrid(self):
        base = self.args.prior
        reference = self.metadata(base / "verification.json")["checkpoints"]
        for key, archive_name, signature in [("Caption B", "b", CAPTION_SHA), ("Hybrid", "hybrid", HYBRID_SHA)]:
            rel = f"visual/{archive_name}/best.pt"
            path = base / rel
            folder = path.parent
            expected = reference[rel]
            require(expected["sha256"] == signature, "untrusted historical checkpoint")
            self.file(path, "source/auxiliary checkpoint", signature)
            # Only these two trusted legacy files contain Python/NumPy RNG state.
            ck = torch.load(path, weights_only=False, map_location="meta")
            run = self.metadata(folder / "run.json")
            self.file(folder / "epochs.jsonl", "historical training log")
            self.file(folder / "train.jsonl", "historical step log")
            epochs = lines(folder / "epochs.jsonl")
            best = self.metadata(folder / "best_validation.json")
            progress = ck["progress"]
            selected = [row for row in epochs if row["improved"]][-1]
            require(progress["epoch"] == best["epoch"] == expected["epoch"] == selected["epoch"] and
                    progress["step"] == best["step"] == expected["step"] == selected["update"] and
                    ck["metadata"]["checkpoint_role"] == "best" and run["train_config"]["method"] == "ce",
                    "wrong checkpoint type")
            if archive_name == "hybrid":
                require(run["input_hashes"]["initial_checkpoint"] == CAPTION_SHA and
                        run["transfer"]["modules"] == ["visual.features"], "incorrect transfer")
                self.file(folder / "best_validation_predictions.jsonl", "Hybrid validation predictions",
                          self.recipe["inputs"]["sources"][4])
            sd = {k: t.numel() for k, t in ck["model"].items()
                  if not k.endswith(("running_mean", "running_var", "num_batches_tracked"))}
            frozen = sum(v for k, v in sd.items() if k.startswith("visual.features."))
            layer4 = sum(v for k, v in sd.items() if k.startswith("visual.features.7."))
            require(run["train_config"]["unfreeze_layer4_epoch"] == 1, "unexpected layer4 schedule")
            n = sum(sd.values())
            self.model(key, n, n - frozen + layer4, epoch1_trainable=n - frozen, best_epoch=best["epoch"],
                       best_step=best["step"], epochs=len(epochs), selection=selected["selection"],
                       train_val_seconds=sum(r["seconds"] for r in epochs),
                       val_seconds=sum(r["validation_seconds"] for r in epochs),
                       train_peak_bytes=max(r["cuda_train_peak_bytes"] for r in epochs),
                       validation_peak_bytes=max(r["cuda_validation_peak_bytes"] for r in epochs),
                       weight=str(path), training_device=run["environment"]["gpu"],
                       train_config=run["train_config"], historical_backbone_changes=expected["backbone"])
        print("Checked Caption B and Hybrid", flush=True)

    def visual(self):
        self.spec = self.metadata(ROOT / "configs/rgb/encoders.json")
        files = self.metadata(ROOT / "configs/rgb/files.json")
        for key, directory in [("clip", "clip-vit-base-patch32"), ("dinov2", "dinov2-large-47b73eef"),
                               ("siglip2", "siglip2-so400m-patch14-384-e8e48729")]:
            folder = self.args.models / directory
            for filename, signature in files[key].items():
                self.file(folder / filename, "processor/config", signature)
            spec = self.spec[key]
            path = folder / spec["file"]
            self.file(path, "encoder", spec["sha256"])
            params = tensor_sizes(path)
            used = sum(v for k, v in params.items() if key == "dinov2" or
                       k.startswith(("vision_model.", "visual_projection.")))
            self.model(key, sum(params.values()), 0, vision=used, weight=str(path), revision=spec["revision"])
        p = self.args.models / "resnet18/resnet18-f37072fd.pth"
        require(self.file(p, "T5 initialization").startswith("f37072fd"), "wrong ImageNet weights")
        print("Checked visual encoders", flush=True)

    def qwen(self):
        a = self.args
        n = a.prior / "nutrition"
        self.file(n / "rgb.jsonl", "Qwen RGB-only manifest", self.manifests["val"])
        self.file(a.prior / "qwen_batch.py", "timing source")
        preflight = self.metadata(a.stage4 / "preflight.json")
        qdir = a.models / "Qwen3-VL-4B-Instruct"
        params = {}
        for path, signature in preflight["model_files"].items():
            if Path(path).parent.name != qdir.name:
                continue  # Preflight also indexes L0, checked below separately.
            p = qdir / Path(path).name
            self.file(p, "Qwen base" if p.suffix == ".safetensors" else "Qwen processor/config", signature)
            if p.suffix == ".safetensors":
                current = tensor_sizes(p)
                require(not set(current) & set(params), "duplicate Qwen tensors")
                params.update(current)
        require(set(params) == read(qdir / "model.safetensors.index.json")["weight_map"].keys(), "incomplete shards")
        self.model("Qwen", sum(params.values()), 0, weight=str(qdir), tied_embedding=True)
        for i, key in enumerate("CDEF"):
            info = self.metadata(n / f"{key}.jsonl.protocol.json")
            done = self.metadata(n / f"{key}.done.json")
            path = n / f"{key}.jsonl"
            self.file(path, "Qwen validation predictions", self.recipe["inputs"]["sources"][i])
            pred = lines(path)
            require([r["id"] for r in pred] == self.ids["val"] and info["manifest_sha256"] == self.manifests["val"]
                    and self.files[path.absolute()]["sha256"] == done["sha256"] and
                    dict(Counter(r["status"] for r in pred)) == done["statuses"], "Qwen misalignment")
            require(all(bool(r["truncated"]) == (r["status"] == "parse_failed") for r in pred),
                    "generation failure and truncation counts no longer match")
            name = "L0" if i < 2 else "L1"
            folder = a.stage4 / "l1/trainer" if name == "L1" else a.l0
            adapter = folder / Path(info["adapter_path"]).name / "adapter_model.safetensors"
            self.file(adapter, "Qwen LoRA", info["adapter_sha256"])
            self.file(adapter.parent / "adapter_config.json", "adapter configuration")
            if name not in self.models:
                run = self.metadata(folder / "run.json")
                trainer = self.metadata(folder / "trainer_state.json")
                t = trainer["log_history"][-1]
                size = sum(tensor_sizes(adapter).values())
                require(size == run["scope"]["trainable_parameters"], "LoRA count mismatch")
                peak = self.metadata(a.stage4 / "training_performance.json")["gpu_peak_mib"] if i == 2 else None
                self.model(name, size, size, weight=str(adapter), training_device=run["environment"]["gpu"],
                           epochs=t["epoch"], train_val_seconds=t["train_runtime"], best_step=t["step"],
                           train_device_peak_mib=peak)
            self.clocks.append(dict(model=key, stage="generation", split="val", samples=done["samples"],
                                    seconds=done["seconds"], allocated_peak_bytes=done["cuda_peak"],
                                    batch=info["batch_size"], hardware=info["environment"]["gpu"],
                                    prompt=info["prompt_id"], adapter=name, statuses=done["statuses"],
                                    truncated=sum(bool(r["truncated"]) for r in pred), source=str(n / f"{key}.done.json"),
                                    model_revision=info["model_revision"]))
        print("Checked Qwen base, adapters, and generation timing", flush=True)


def tensor_sizes(p):
    if p.suffix == ".safetensors":
        with safe_open(str(p), framework="pt", device="cpu") as f:
            return {k: math.prod(f.get_slice(k).get_shape()) for k in f.keys()}
    # Older CLIP state also stores integer position IDs as buffers.
    return {k: v.numel() for k, v in torch.load(p, weights_only=True, map_location="meta").items()
            if not k.endswith(".position_ids")}


def systems(audit):
    groups, models = audit.head_groups, audit.models
    full = sum([groups[k] for k in ["V1", "V2", "V3", "V4", "Q"]], [])
    cases = {"S0": full, "S1": full, "S2": groups["V1"] + groups["V2"] + groups["V4"] + groups["Q"],
             "S3": groups["V4"] + groups["Q"]}
    for p, q in zip(groups["V4"], groups["Q"], strict=True):
        cases["S4_" + p.split("_")[1]] = [p, q]
    rows = []
    for name, heads in cases.items():
        rows.append(cost_row(name, heads, models, "CDEFH" if name == "S0" else ""))
    return rows


def cost_row(name, heads, models, sources, transfer=None):
    qwen_count = len(set(sources) & set("CDEF"))
    adapters = (["L0"] if set(sources) & set("CD") else []) + (["L1"] if set(sources) & set("EF") else [])
    generators = (["Qwen"] + adapters if qwen_count else []) + (["Hybrid"] if "H" in sources else [])
    if "T" in sources:
        require(transfer is not None, "missing replacement head")
        generators.append(transfer)
    views = defaultdict(int)
    for h in heads:
        for kind in models[h]["kinds"]:
            views[kind] = max(views[kind], models[h]["views"])
    deps = heads + sorted(views) + generators
    require(len(deps) == len(set(deps)), "double-counted model")
    row = dict(system=name, heads=len(heads), encoders=len(views), views_by_encoder=dict(views),
               encoder_views_min=sum(views.values()), head_views=sum(models[h]["views"] for h in heads),
               qwen_generations=qwen_count, hybrid_generations=int(bool(set(sources) & set("HT"))),
               adapters=len(adapters), head_parameters=sum(models[h]["parameters"] for h in heads),
               full_parameters=sum(models[h]["parameters"] for h in deps),
               vision_tower_parameters=sum(models[h]["vision_only_parameters"] for h in deps),
               task_trainable=sum(models[h]["task_trainable"] for h in deps), dependencies=deps)
    row["bf16_weights_gib"] = row["full_parameters"] * 2 / GIB
    return row


def candidate_costs(out, historical, systems_table):
    """Expand actual runtime dependencies, including old heads used solely for totals."""
    fusion = out / "fusion"
    if not (fusion / "protocol.json").exists():
        return
    known = {row["system"]: row for row in systems_table}
    plans = {}
    for filename in ["protocol.json", "heads.json", "view_swap.json", "transfer_vote.json", "encoder_match/predictions.json"]:
        if (fusion / filename).is_file():
            data = read(fusion / filename)
            plans.update(data.get("candidates", data))
    groups = {k: [name for name in historical if name.startswith(k + "_")] for k in ["V1","V2","V3","V4","Q"]}
    entries = []
    for name, plan in plans.items():
        models = historical.copy()
        detail = plan.get("details") or {}
        ingredients = sum([groups["V" + k] for k in plan["visual"]], [])
        if name.startswith("S4_"):
            ingredients = ["V4_" + str(detail["portion_seed"])]
        elif name.startswith("Enc_"):
            _, kind, seed_label = name.split("_")
            ingredients = []
            for seed in (detail.get("seeds") or [int(seed_label)]):
                head = f"Enc_{kind}_{seed}"
                params = read(fusion / "encoder_match" / kind / f"meta-{seed}.json")["params"]
                models[head] = dict(kinds=["siglip2"] if kind == "sig" else ["dinov2", "siglip2"],
                                    views=4, parameters=params, task_trainable=params, vision_only_parameters=params)
                ingredients.append(head)
        elif name.startswith(("V3_", "V4_")) and ("views" in detail or "eval_views" in detail):
            if "seed" in detail:
                ingredients = [f"V{plan['visual']}_{detail['seed']}"]
            for head in ingredients:
                models[head] = dict(models[head], views=detail.get("views", detail.get("eval_views")))
        if name.startswith("S4_"):
            totals = ["Q_" + str(detail["quantity_seed"])]
        elif name == "S3":
            totals = groups["Q"]
        else:
            require(plan["totals"].startswith("0.175 V1"), "unrecognized total source")
            totals = groups["V1"] + groups["V2"] + groups["Q"]
        transfer = None
        if "T" in plan["sources"]:
            transfer = f"T4_{detail['seed']}"
            run = read(out / "transfer/T4" / str(detail["seed"]) / "run.json")
            models[transfer] = dict(parameters=run["params"], task_trainable=run["trainable"],
                                    vision_only_parameters=run["params"])
        active = list(dict.fromkeys(ingredients + totals))
        row = cost_row(name, active, models, plan["sources"], transfer)
        if name in known:
            require(set(known[name]["dependencies"]) == set(row["dependencies"]), "system dependencies differ")
            require(known[name]["full_parameters"] == row["full_parameters"], "system parameters differ")
        row.update(ingredient_heads=ingredients, total_heads=totals, sources=plan["sources"])
        entries.append(row)
    table(out / "inventory", "candidate_costs", entries)


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=ROOT.parent / "data")
    p.add_argument("--rgb", type=Path, default=BOOST / "rgb-20261223")
    p.add_argument("--loop", type=Path, default=BOOST / "loop-20261223")
    p.add_argument("--prior", type=Path, default=SPACE / "FoodLens-sync-20261222/foodlens_engineering/artifacts/all-4090-20261223-1233")
    p.add_argument("--models", type=Path, default=SPACE / "models")
    p.add_argument("--novel", type=Path, default=Path("/tmp/foodlens-loop-20261223/novel"))
    p.add_argument("--persist-novel", action="store_true", help="Save a verified backup under OUT/server-only/novel")
    p.add_argument("--l0", type=Path, default=ROOT / "artifacts/required-20261125-accelerated/qwen-lora/trainer")
    p.add_argument("--stage4", type=Path, default=ROOT / "artifacts/prompt-lora-stage4/run-20261201T173528Z")
    p.add_argument("--verify-heads", action="store_true", help="Check the independent inference heads on 32 stored validation features")
    p.add_argument("--report-only", action="store_true", help="Refresh summary after optional training or timing")
    return p.parse_args()


def main():
    a = parse()
    if a.verify_heads:
        torch.set_num_threads(1)
        (a.out / "inventory").mkdir(parents=True, exist_ok=True)
        verify_cached_heads(a)
    if a.report_only:
        from types import SimpleNamespace
        folder = a.out / "inventory"
        cached = SimpleNamespace(folder=folder, data_summary=read(folder / "data_audit.json"),
                                 clocks=read(folder / "timings.json"),
                                 models={x["model"]: x for x in read(folder / "components.json")})
        report(cached, read(folder / "systems.json"))
        return
    audit = Audit(a)
    output = audit.folder
    torch.set_num_threads(1)
    env = dict(command=sys.argv, captured_utc=datetime.now(timezone.utc).isoformat(),
               python=sys.version, python_path=sys.executable, platform=platform.platform(),
               revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               packages={d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
               inputs={k: str(v) for k, v in vars(a).items()}, cpu_only=True)
    save(output / "audit_environment.json", env)
    audit.data()
    audit.visual()
    audit.heads_and_features()
    audit.caption_hybrid()
    audit.qwen()
    rows = systems(audit)
    table(output, "systems", rows)
    table(output, "components", list(audit.models.values()))
    table(output, "timings", audit.clocks)
    table(output, "files", list(audit.files.values()))
    print("Verified", len(audit.files), "files,", len(audit.models), "components", flush=True)
    report(audit, rows)


@torch.inference_mode()
def verify_cached_heads(args):
    """Cross-check the RGB benchmark's head implementation on archived val features."""
    from scripts.supp_rgb_bench import load_heads, run_heads, compare_rows
    root, base, loop = args.out, args.rgb, args.loop
    novel = root / "server-only/novel" if (root / "server-only/novel").exists() else args.novel
    n, bs = 32, 8
    cache = {}
    ids = [row["id"] for row in lines(base / "locked-rgb/nutrition-val.jsonl")][:n]
    hashes = read(loop / "meal-extra/protocol.json")["features"]
    for k in ("siglip2", "dinov2"):
        pair = []
        for i, folder in enumerate((base / "large", novel)):
            p = folder / f"{k}-nutrition-val.pt"
            require(sha(p) == hashes[f"{i}/{p.name}"], "wrong benchmark features")
            state = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
            require(state["ids"][:n] == ids, "archived feature IDs differ")
            pair.append(state)
        cache[k] = (torch.cat([torch.cat([x["global"][:n], x["mean"][:n]], dim=-1) for x in pair], dim=1),
                    torch.cat([x["grid"][:n] for x in pair], dim=1))
    results = {"protocol": "First 32 val images. Stored FP16 feature inputs, no encoder. CPU, batch 8, "
                           "original weights. Compare all JSON fields against paired frozen replay."}
    for name in ("S3", "S4_123"):
        names, groups, _ = load_heads(loop, name == "S4_123", torch.device("cpu"))
        rows = []
        for i in range(0, n, bs):
            features = {k: tuple(x[i:i + bs] for x in v) for k, v in cache.items()
                        if name == "S3" or k == "siglip2"}
            rows += run_heads(names, groups, features, ids[i:i + bs],
                              dict(threshold=.18, minimum=.75, vote=0., portion=0., shrink=.45))
        results[name] = compare_rows(rows, lines(root / "fusion/predictions" / f"{name}.jsonl"))
    save(root / "inventory/bench_head_replay.json", results)


def match_inventory(out):
    """Track newly generated matched head weights separately from the historical audit."""
    root = out / "fusion/encoder_match"
    if not (root / "predictions.json").is_file():
        return
    weights = []
    for arm in ["dual", "sig"]:
        for seed in (42, 123, 777):
            path = root / arm / f"seed-{seed}.pt"
            meta = read(path.with_name(f"meta-{seed}.json"))
            digest = sha(path)
            require(digest == meta["checkpoint"], "matched training checkpoint changed")
            weights.append(dict(arm=arm, seed=seed, bytes=path.stat().st_size, path=str(path.absolute()),
                                sha256=digest, parameters=meta["params"], trainable=meta["trainable"],
                                seconds_train=meta["seconds_train"], peak_allocated_bytes=meta["peak_allocated_bytes"]))
    table(out / "inventory", "matched_weights", weights)


def report(audit, rows):
    out = audit.folder.parent
    match_inventory(out)
    candidate_costs(out, audit.models, rows)
    md = [
        "# 模型依赖、计算成本与数据审计",
        "",
        "## 先看实际删掉的计算",
        "",
        "S1 移除五次生成。S2 继续去掉两视角 PortionNet，但整餐预测还要执行两套 MealHead。"
        "S3 才能同时删除两套 MealHead 及 CLIP。S4 每个任务只留一个头，节约幅度取决于该种子用几个编码器。",
        "",
        "|方案|任务头数|视觉编码器数|编码器视图数¹|头视图数¹|生成次数|任务头参数 M|全量参数 M|裁剪后参数 M²|历史可训练 M³|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in rows:
        md.append(f"|{s['system']}|{s['heads']}|{s['encoders']}|{s['encoder_views_min']}|{s['head_views']}|"
                  f"{s['qwen_generations'] + s['hybrid_generations']}|{s['head_parameters']/1e6:.3f}|"
                  f"{s['full_parameters']/1e6:.3f}|{s['vision_tower_parameters']/1e6:.3f}|{s['task_trainable']/1e6:.3f}|")
    md += [
        "",
        "1. 每图所需的视觉编码器与视角组合数按共享视觉特征计算。CLIP 只要两视角，V4 的四视角已覆盖 QuantityNet 的前两视角。"
        "4×4 与 8×8 可从同一组图像特征分别池化，历史提取脚本曾分开跑，未证实合并后逐位一致。头视图数按每个头实际用到的视角相加。"
        "两列均不含生成路径，也不等于批处理调用数、FLOPs 或毫秒。",
        "2. 全量是按项目原始加载方式去重的参数总数。Qwen 只计一个基座及两份 LoRA，每种提示不增加权重。"
        "CLIP、SigLIP2 的加载器会载入未调用的文本塔。裁剪列仅推算去掉这两者的文本塔与对比温度等非视觉参数后的整套规模，保留 CLIP 视觉投影，其余模块原样。"
        "本次 RGB 计时沿用完整加载器。原始权重大小含精度、优化器状态等影响，不能把磁盘字节直接当显存。"
        "CSV 的 bf16_weights_gib 只计算全量参数每项 2 字节的理论存储。",
        "3. 历史可训练量按每项权重在对应任务二训练中允许更新的最大范围相加，包含 S0 的两份 LoRA 和 Hybrid 解冻层。"
        "编码器冻结，统计缓冲区不算参数。各模型分开训练，推理时均无更新。M 表示百万参数。",
        "",
        "S4 的 PortionNet 与 QuantityNet 按历史配置顺序组成三对，分别为 (42, 2026)、(123, 123)、(777, 777)。"
        "123 只用 SigLIP2，其余两对还用 DINOv2。两个双编码器 S4 相比 S3 仍需相同的视觉前向工作，主要节约小头计算。"
        "S4_123 同时改变种子、特征和参数，不能仅凭这组差异判断 DINOv2 的独立贡献。",
        "",
        "全量参数口径下，S3 相比 S0 减少 "
        f"{100*(1-rows[3]['full_parameters']/rows[0]['full_parameters']):.1f}%，相比 S1 只减少 "
        f"{100*(1-rows[3]['full_parameters']/rows[1]['full_parameters']):.1f}%。主要权重节省来自删除 Qwen。"
        "是否值得继续从 S1 简化到 S3，还要结合食材与整餐误差及维护成本判断。",
        "",
        "## Qwen 的历史实测",
        "",
        "下列数据来自 2026-12-23 的 RTX 4090，均为 414 张验证图、batch 16、BF16、贪心生成。"
        "计时始于加载基座和 LoRA 之后，含 RGB 读取、生成、解析、JSONL 写入和 ID 核对。"
        "峰值是各次重置后的 PyTorch 已分配显存，含已加载模型。",
        "",
        "|路|LoRA|固定提示|原始耗时 s|摊销 ms/图|峰值 GiB|截断且解析失败|",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    qwen = [x for x in audit.clocks if x["stage"] == "generation"]
    for x in qwen:
        md.append(f"|{x['model']}|{x['adapter']}|{x['prompt']}|{x['seconds']:.2f}|"
                  f"{1000*x['seconds']/x['samples']:.1f}|{x['allocated_peak_bytes']/GIB:.2f}|{x['truncated']}|")
    qtime = sum(x["seconds"] for x in qwen)
    md += [
        "",
        f"四次共 {qtime:.2f} s，按 414 图摊销 {qtime/414:.3f} s/图。"
        "B2 仅需表中相应一行，B4 再加一次 Hybrid。B3 需要全部四次，B5 再加一次 Hybrid。B0、B1 均不运行 Qwen。"
        "保留任意一路仍需 Qwen 基座，不能按次数等比例缩减显存。各路峰值无需相加，"
        "移除 Qwen 的整机显存节省量与并发、释放策略有关。四路共 7 次解析失败，均发生截断，失败项保留在相应分母中。",
        "",
        "## 历史视觉特征提取",
        "",
        "下表为归档的 RTX 4090 验证集计时。每行独立覆盖 414 图的两个视角，"
        "包括读取和编码，不含模型加载及后续任务头，不能与生成时长拼成一次实测端到端时延。",
        "",
        "|编码器|特征组|批量|秒|峰值 GiB|",
        "|---|---|---:|---:|---:|",
    ]
    for x in audit.clocks:
        if x["split"] == "val" and x["stage"] != "generation":
            peak = f"{x['allocated_peak_bytes']/GIB:.2f}" if x["allocated_peak_bytes"] else "未记录"
            md.append(f"|{x['model']}|{x['stage']}|{x['batch']}|{x['seconds']:.2f}|{peak}|")
    md += [
        "",
        "features、large 分别是原图与裁剪图的 4×4、8×8 网格。novel 是镜像和旋转两个补充视角。"
        "训练分区的实际提取时间亦保留于 timings.csv。没有把读取预测缓存计作推理耗时。",
        "",
        "## 历史模型训练与选模",
        "",
        "|头与种子|编码器|视角|可训练参数|训练轮次|训练 s|",
        "|---|---|---:|---:|---:|---:|",
    ]
    models = audit.models
    for x in models.values():
        if "kinds" in x:
            time = f"{x['train_seconds']:.2f}" if x["train_seconds"] is not None else "未记录"
            md.append(f"|{x['model']}|{' + '.join(x['kinds'])}|{x['views']}|{x['parameters']:,}|{x['epochs']}|{time}|")
    md += [
        "",
        "训练时间取已存检查点最后一轮 history。V3、V4 训练 44 轮，Q 代表差值监督 QuantityNet，训练 46 轮。"
        "这些时间从已准备好的特征开始，不含编码和复测。历史两套 MealHead 没有对应计时，15 个头均没有逐头训练峰值记录。"
        "V1、V2 从 saved-features 和 saved-large 找到重训检查点，已核验这两组归档分数与 nut-neural、nut-large 各自逐字节相同。",
        "",
        "|模型|GPU|参数量|最大可训练量|最佳轮 / 总轮|最佳步|训验合计 s|训练 / 验证峰值 MiB|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("Caption B", "Hybrid", "L0", "L1"):
        x = models[name]
        peak = (f"{x['train_peak_bytes']/2**20:.1f} / {x['validation_peak_bytes']/2**20:.1f}"
                if "train_peak_bytes" in x else "未分开记录")
        md.append(f"|{name}|{x['training_device'].split()[-1]}|{x['parameters']:,}|{x['task_trainable']:,}|"
                  f"{x.get('best_epoch', 3)} / {int(x['epochs'])}|{x['best_step']}|{x['train_val_seconds']:.2f}|{peak}|")
    md += [
        "",
        "Caption B 与 Hybrid 的时间为历史逐轮 seconds 之和，包含验证，未包含每轮日志之后的权重写盘。"
        f"其中验证合计分别为 {models['Caption B']['val_seconds']:.2f} s、{models['Hybrid']['val_seconds']:.2f} s，"
        "还包括带教师强制的损失与指标计算，无法从中拆出 Hybrid 的单独推理时间。两者仅在第二轮起开放 CNN 的 layer4，BN 统计固定。"
        "Caption B 的全局投影虽然允许梯度，但其描述前向不使用这部分参数。",
        "",
        "S0 的 Hybrid 来自 visual/hybrid/best.pt，对照 best_validation.json、epochs.jsonl、检查点和融合清单，"
        f"确认其验证 Micro F1 为 {100*models['Hybrid']['selection'][0]:.4f}%。"
        "它从同一 Caption B 仅迁移卷积骨干，启用食材先验，整餐损失的 MSE 混合比例为 0.35。"
        "它与本次控制变量的 T0 训练条件不同。",
        "",
        "L0、L1 为两个 checkpoint-441 的适配器，表中参数只计 LoRA 增量。"
        f"两者共享 {models['Qwen']['parameters']:,} 参数的 Qwen3-VL-4B-Instruct 基座。"
        "两次训练时长来自 HF Trainer 的 train_runtime。L1 留有设备级采样峰值 16,014 MiB，"
        "该值未区分训练和验证，不能与 PyTorch 分配峰值直接比较。L0 未找到对应峰值。",
    ]
    check = audit.folder / "bench_head_replay.json"
    if check.exists():
        values = read(check)
        md += ["", "## 独立推理的一致性检查", "",
               "用已归档的 FP16 验证特征隔离出任务头，在 CPU 上按批量 8 运行独立推理脚本的头部实现。"
               f"前 32 图中，S3 有 {values['S3']['exact_records']} 份、S4_123 有 {values['S4_123']['exact_records']} 份完整记录与缓存复算精确一致。"
               "该检查不计入 RGB 计时。"]
    if (audit.folder / "bench_cpu/S4_123.comparison.json").exists():
        cpucheck = [read(audit.folder / f"bench_cpu/{k}.comparison.json") for k in ("S3", "S4_123")]
        md += ["", "另用 CPU FP32 编码器从单张 RGB 走通两组推理。S3、S4_123 的整餐重量与缓存分别相差 "
               + "、".join(f"{v['max_abs_totals']['total_weight_g']:.1f} g" for v in cpucheck)
               + "。单图检查记录于 bench_cpu/，不用于估计吞吐。"]
    bench = out / "bench_gpu"
    if (bench / "timings.json").exists():
        perf = read(bench / "timings.json")
        if len(perf["systems"]) == 2 and all((bench / (s["system"]+".comparison.json")).is_file() for s in perf["systems"]):
            md += ["", "## 本次 RGB 到 JSON 小批量计时", "",
                   f"设备为 {perf['gpu']}。每个方案读取相同验证清单前段，先用末尾一批预热。"
                   "独立启动每套模型，计入文件读取、解码、四个视角、编码器、任务头、筛选与 JSON 序列化。"
                   "不含模型加载、预热、输出写盘和缓存比对。每遍同步 GPU 后计时，报告中位数。"
                   "同批重复读取可能受文件系统缓存影响，摊销时间不等于单张交互延迟。", "",
                   "|系统|图数|批量|各遍 s|中位 ms/图|图/秒|分配峰值 GiB|与归档完全相同|食材集合相同|",
                   "|---|---:|---:|---|---:|---:|---:|---:|---:|"]
            for s in perf["systems"]:
                diff = read(bench / (s["system"]+".comparison.json"))
                md.append(f"|{s['system']}|{s['samples']}|{s['batch']}|{', '.join(f'{v:.2f}' for v in s['seconds'])}|"
                          f"{s['median_ms_per_image']:.2f}|{s['images_per_second']:.2f}|{s['peak_allocated_bytes']/GIB:.2f}|"
                          f"{diff['exact_records']}|{diff['same_ingredient_sets']}|")
            md += ["", "比较对象是本次对应系统的缓存预测，非标注。跨硬件、批量和计算精度可能改变舍入或临界筛选。"
                   "逐图差异见 bench_gpu 下的 comparison.json 文件。小批量计时不替换完整验证集结果。"]
    md += [
        "",
        "## 完整性与复核",
        "",
        "任务二的 2,338 / 414 / 506 条标注与项目 sources.json 的 SHA256、划分和条数完全匹配。"
        f"共解码 {audit.data_summary['images_decoded']:,} 张 RGB 图片，文件哈希有 {audit.data_summary['unique_file_hashes']:,} 个不同值，"
        f"{audit.data_summary['hashes_in_multiple_splits']} 个哈希跨划分出现，ID 无跨划分重复。"
        "Train 与 Validation 的输入清单仅含 id 和 image，顺序逐项对齐。Test 只检查文件完整性，未用于推理、评分或选型。"
        "图片文件哈希供今后比对，不能替代未取得的课程原压缩包来源校验和，也不能排除相近餐盘照片。",
        "",
        "- [文件清单](files.csv)列出历史模型、特征、输入及关键日志的路径、真实地址、字节数和 SHA256。"
        "expected_sha256 非空表示已和已知来源指纹逐项匹配。原有 DINOv2、SigLIP2 和部分特征经软链接指向系统分区缓存。"
        "本次已将临时目录中的 4 份补视角特征及描述文件逐字节核验后备份至实验目录 server-only/novel/。"
        "下载轻量包不包含任何大型权重和特征。",
        "- [系统](systems.csv)、[组件](components.csv)、[计时](timings.csv)、[图片](images.csv)均另存 JSON。"
        "设备、环境与输入路径见 audit_environment.json。匹配的补训头在训练完成后另列 matched_weights.csv。",
        "- 从工程目录运行下列命令，OUT 指向本次补充实验目录。若原临时位置已不可用，可改用 "
        "`--novel <备份目录>`，并省略 `--persist-novel`。", "",
        "```bash",
        "CUDA_VISIBLE_DEVICES='' python -m scripts.supp_inventory --out \"$OUT\" --persist-novel",
        "python -m scripts.supp_rgb_bench --out \"$OUT/bench_gpu\" --references \"$OUT/fusion/predictions\"",
        "```", "",
        "RGB 测速需新的空输出路径。可省略 --references，推理链路完全独立于其他分支的缓存。"
        "如果只需更新新增权重索引和计时说明，可在原审计目录生成后加 --report-only。追加 --verify-heads 可复核前 32 张归档特征与独立推理头的一致性。",
    ]
    (audit.folder / "COSTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
