"""Measure S3/S4_123 from RGB file reads through JSON serialization.

No reference list, labels or feature caches are loaded on the prediction path.
After timing, compare recorded outputs to the corresponding frozen validation replays.
"""
import argparse
import gc
import json
from pathlib import Path
import platform
from statistics import median
import sys
import time

import numpy as np
from PIL import Image, ImageOps
import torch

from foodlens.data import read_jsonl, safe_image_path
from foodlens.runtime import write_json
from foodlens.schema import TOTAL_FIELDS, validate_record
from scripts.ensemble import sha
from scripts.loop_meal import PortionNet, predict
from scripts.loop_quantity import QuantityNet, estimate
from scripts.loop_records import output
from scripts.rgb_features import SPECS, encode, load_encoder

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT.parents[1]
BOOST = SPACE / "FoodLens-boost-20261223/foodlens_engineering/artifacts"
MODEL_DIRS = {"dinov2": "dinov2-large-47b73eef", "siglip2": "siglip2-so400m-patch14-384-e8e48729"}
MANIFEST_SHA = "0ff20634dda9a31e20942845fa798b2e109e645bde2eee6abe0f7711221930d9"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def crops(path):
    """Decode once and replicate Views and PlateViews in their original order."""
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    w, h = rgb.size
    def crop(box):
        return rgb.crop(tuple(round(f * size) for f, size in zip(box, (w, h, w, h), strict=True)))
    return [rgb, crop((0.20, 0, 1, 0.95)), ImageOps.mirror(crop((0.18, 0, 1, 1))),
            crop((0.27, 0.10, 0.94, 0.94)).transpose(Image.Transpose.ROTATE_90)]


def load_heads(loop, single, device):
    groups, names, fingerprints = [], None, {}
    for stage in ["meal-extra", "quant-difference"]:
        folder = loop / stage
        protocol = read(folder / "protocol.json")
        require(names is None or names == protocol["vocabulary"], "vocabulary mismatch")
        names = protocol["vocabulary"]
        seeds = protocol["config"]["seeds"]
        group = []
        for seed in [123] if single else seeds[::2] + seeds[1::2]:
            path = folder / f"seed-{seed}.pt"
            digest = sha(path)
            expected = protocol["checkpoints"].get(path.name) or protocol["checkpoints"][str(seed)]
            require(digest == expected, "checkpoint changed")
            fingerprints[f"{stage}/{seed}"] = digest
            state = torch.load(path, weights_only=True, map_location=device)
            require(state["seed"] == seed and state["config"] == protocol["config"], "wrong checkpoint")
            if stage == "meal-extra":
                net = PortionNet(*state["dimensions"], state["prevalence"], state["config"])
                require(names == state["names"], "ingredient order changed")
            else:
                require(state["differences"] and state["config"]["pair_weight"] == 0.6, "wrong quantity protocol")
                net = QuantityNet(state["dims"], state["prior"], state["config"])
            net.to(device).eval()
            net.load_state_dict(state.pop("parameters"))
            require(state["kinds"] == (["siglip2"] if seed == 123 else ["dinov2", "siglip2"]), "wrong features")
            group.append((net, state))
        groups.append(group)
    return names, groups, fingerprints


def standardized(blocks, state, quantity):
    result = []
    for col, (mean, std) in enumerate(state["stats" if quantity else "feature_stats"]):
        x = torch.cat([blocks[k][col] for k in state["kinds"]], -1)
        if quantity:
            x = x[:, :2]
        result.append(((x.float() - mean) / std).clamp(-8, 8).half())
    return result


def run_heads(names, groups, arrays, ids, rule):
    portions = []
    for net, state in groups[0]:
        x, grid = standardized(arrays, state, False)
        portions.append(predict(net, x, grid, state["target_stats"]))
    presence, mass, counts = [torch.stack(x).mean(0).double().numpy() for x in zip(*portions, strict=True)]
    totals = []
    for net, state in groups[1]:
        x, grid = standardized(arrays, state, True)
        center, scale = state["targets"]
        y, *_ = estimate(net, x.flatten(0, 1).float(), grid.flatten(0, 1).float(), center, scale)
        totals.append((y * scale + center).clamp_min(0).unflatten(0, x.shape[:2]).mean(1).cpu())
    arr = dict(presence=presence, mass=mass, count=counts[:, 5],
               totals=torch.stack(totals).mean(0).double().numpy()[:, :5])
    require(all(np.isfinite(v).all() for v in arr.values()), "nonfinite predictions")
    return output(names, arr, ids, [], rule)


def rgb_features(encoders, images, device):
    blocks = {}
    for k, (net, side, resample, mean, std) in encoders.items():
        batch = np.stack([np.asarray(v.resize((side, side), resample)) for row in images for v in row])
        pixels = torch.from_numpy(batch).to(device)
        pixels = ((pixels.float() / 255 - mean) / std).permute(0, 3, 1, 2).contiguous()
        # Preserve historical fp16 feature and standardized input rounding without disk I/O.
        features = {name: t.unflatten(0, (len(images), 4)).half()
                    for name, t in encode(net, k, pixels.to(net.dtype), True, 8).items()}
        blocks[k] = (torch.cat([features["global"], features["mean"]], -1), features["grid"])
    return blocks


def compare_rows(generated, reference):
    ref = {r["id"]: r["record"] for r in reference}
    require(len(ref) == len(reference) == 414, "missing or duplicate replay ID")
    diffs = []
    for row in generated:
        a, b = row["record"], ref[row["id"]]
        ma, mb = [{v["name"]: v["weight_g"] for v in r["items"]} for r in [a, b]]
        diffs.append(dict(id=row["id"], exact=a == b, same_set=ma.keys() == mb.keys(),
                          added=sorted(ma.keys() - mb.keys()), removed=sorted(mb.keys() - ma.keys()),
                          max_abs_union_item_g=max([abs(ma.get(k, 0)-mb.get(k, 0)) for k in ma.keys() | mb.keys()] or [0]),
                          abs_totals={k: abs(a[k] - b[k]) for k in TOTAL_FIELDS}))
    return dict(exact_records=sum(d["exact"] for d in diffs), same_ingredient_sets=sum(d["same_set"] for d in diffs),
                max_abs_union_item_g=max(d["max_abs_union_item_g"] for d in diffs),
                max_abs_totals={k: max(d["abs_totals"][k] for d in diffs) for k in TOTAL_FIELDS},
                per_image=diffs)


@torch.inference_mode()
def run_system(a, arm, manifest, device):
    single = arm == "S4_123"
    names, groups, fingerprints = load_heads(a.loop, single, device)
    encoders = {}
    for k in ["siglip2"] if single else ["dinov2", "siglip2"]:
        folder = a.models / MODEL_DIRS[k]
        config = read(folder / "preprocessor_config.json")
        net = load_encoder(k, folder, device)
        encoders[k] = (net, SPECS[k]["nutrition"], config["resample"],
                       torch.tensor(config["image_mean"], device=device),
                       torch.tensor(config["image_std"], device=device))
        fingerprints[k] = SPECS[k]["sha256"]
    formal = read(ROOT / "configs/loop/formal.json")["meal"]
    rule = {k: formal[k] for k in ("threshold", "minimum", "shrink")}
    rule.update(vote=0., portion=0.)

    def one_batch(batch):
        images = [crops(safe_image_path(a.data, r["image"])) for r in batch]
        blocks = rgb_features(encoders, images, device)
        rows = run_heads(names, groups, blocks, [r["id"] for r in batch], rule)
        return "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(a.warmup):
        one_batch(manifest[-a.batch:])
    sync()
    baseline = None
    if device.type == "cuda":
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    seconds, output_text = [], None
    for _ in range(a.repeats):
        sync()
        start = time.perf_counter()
        payload = "".join(one_batch(manifest[i:min(i+a.batch, a.n)]) for i in range(0, a.n, a.batch))
        sync()
        seconds.append(time.perf_counter() - start)
        require(output_text is None or payload == output_text, "repeated outputs differ")
        output_text = payload
    result = dict(system=arm, samples=a.n, batch=a.batch, warmup_batches=a.warmup, seconds=seconds,
                  median_seconds=median(seconds), median_ms_per_image=1000 * median(seconds) / a.n,
                  images_per_second=a.n / median(seconds), allocated_before_bytes=baseline,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if baseline is not None else None,
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if baseline is not None else None,
                  encoder_dtype=str(next(iter(encoders.values()))[0].dtype), head_dtype="torch.float32",
                  weight_sha256=fingerprints, selection=rule)
    generated = [json.loads(s) for s in output_text.splitlines()]
    require(len(generated) == a.n and [r["id"] for r in generated] == [r["id"] for r in manifest[:a.n]],
            "missing benchmark rows")
    require(not any(validate_record(r["record"]) for r in generated), "invalid benchmark schema")
    dest = a.out / f"{arm}.jsonl"
    dest.write_text(output_text, encoding="utf-8")
    result["prediction_sha256"] = sha(dest)
    return result


def main(a):
    device = torch.device(a.device)
    torch.set_num_threads(a.threads)
    require(a.n > 0 and a.batch > 0 and max(a.n, a.batch) <= 414 and a.repeats > 0 and a.warmup >= 0, "bad sizes")
    require(sha(a.manifest) == MANIFEST_SHA, "unexpected validation RGB manifest")
    manifest = read_jsonl(a.manifest)
    require(len(manifest) == 414 and all(set(r) == {"id", "image"} for r in manifest), "RGB only")
    require(len({r["id"] for r in manifest}) == 414, "duplicate ID")
    a.out.mkdir(parents=True, exist_ok=False)
    timings = dict(command=sys.argv, platform=platform.platform(), torch=torch.__version__,
                   device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                   cuda=torch.version.cuda, threads=a.threads, manifest_sha256=MANIFEST_SHA,
                   order="first n for timing, final batch for warm-up",
                   scope="synchronized RGB file reads, decoding, four views, encoders, heads, CPU selection, in-memory JSON serialization. Excludes model loading, warm-up, output file writes and reference comparisons.",
                   systems=[])
    for name in a.systems:
        result = run_system(a, name, manifest, device)
        timings["systems"].append(result)
        print(name, result["seconds"], "peak_allocated", result["peak_allocated_bytes"], flush=True)
        write_json(a.out / "timings.json", timings)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    # Open recorded predictions only after all timed arms have completed.
    if a.references:
        for name in a.systems:
            reference = a.references / f"{name}.jsonl"
            diff = compare_rows(read_jsonl(a.out / f"{name}.jsonl"), read_jsonl(reference))
            diff["reference_sha256"] = sha(reference)
            write_json(a.out / f"{name}.comparison.json", diff)
            print(name, {k: v for k, v in diff.items() if k != "per_image"}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--references", type=Path)
    p.add_argument("--data", type=Path, default=ROOT.parent / "data")
    p.add_argument("--loop", type=Path, default=BOOST / "loop-20261223")
    p.add_argument("--manifest", type=Path, default=BOOST / "rgb-20261223/locked-rgb/nutrition-val.jsonl")
    p.add_argument("--models", type=Path, default=SPACE / "models")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--systems", choices=["S3", "S4_123"], nargs="+", default=["S3", "S4_123"])
    for arg, default in [("n", 32), ("batch", 8), ("warmup", 1), ("repeats", 3), ("threads", 2)]:
        p.add_argument("--"+arg, type=int, default=default)
    main(p.parse_args())
