"""Replay the selected nutrition policy using frozen statistics. No training labels are loaded."""

import numpy as np
import torch

from foodlens.runtime import write_json, write_jsonl
from scripts.ensemble import indexed, sha
from scripts.frozen_test import read, require
from scripts.loop_meal import PortionNet, predict
from scripts.loop_quantity import QuantityNet, estimate
from scripts.loop_records import output, mix
from scripts.loop_views import VIEWS
from scripts.rgb_features import SPECS, FILES


def visual_data(manifest, folders, split):
    rows = indexed(manifest)
    require(all(set(v) == {"id", "image"} for v in rows.values()), "not RGB-only")
    features = {}
    for k in ("dinov2", "siglip2"):
        blocks = []
        for i, folder in enumerate(folders):
            path = folder / f"{k}-nutrition-{split}.pt"
            block = torch.load(path, weights_only=True, map_location="cpu")
            meta = block["protocol"]
            require(
                block["ids"] == list(rows)
                and meta["task"] == "nutrition"
                and meta["kind"] == k
                and meta["spec"] == SPECS[k]
                and meta["manifest_sha256"] == sha(manifest)
                and meta["grid_side"] == 8
                and meta["processor_sha256"] == FILES[k]["preprocessor_config.json"]
                and (not i or meta["views"] == VIEWS),
                "incompatible features",
            )
            if i:
                require(sha(path) == read(path.with_suffix(".json"))["sha256"], "view cache changed")
            blocks.append(block)
        features[k] = (
            torch.cat([torch.cat((b["global"], b["mean"]), -1) for b in blocks], 1),
            torch.cat([b["grid"] for b in blocks], 1),
        )
    return list(rows), features


def normalize(features, state, quantity):
    stats = state["stats" if quantity else "feature_stats"]
    result = []
    for col, (mean, scale) in enumerate(stats):
        x = torch.cat([features[k][col] for k in state["kinds"]], -1)
        z = ((x.cuda().float() - mean) / scale).clamp(-8, 8).half()
        require(torch.isfinite(z).all().item(), "nonfinite grid")
        result.append(z)
    return result


@torch.inference_mode()
def evaluate_heads(folder, features, names, quantity):
    protocol = read(folder / "protocol.json")
    require(names == protocol["vocabulary"], "vocabulary mismatch")
    components = []
    seeds = protocol["config"]["seeds"]
    for seed in seeds[::2] + seeds[1::2]:
        path = folder / f"seed-{seed}.pt"
        require(
            sha(path) == protocol["checkpoints"][path.name if quantity else str(seed)],
            "checkpoint changed",
        )
        ck = torch.load(path, map_location="cuda", weights_only=True)
        require(ck["seed"] == seed and ck["config"] == protocol["config"], "model configuration changed")
        x, g = normalize(features, ck, quantity)
        if quantity:
            require(ck["differences"] and ck["config"]["pair_weight"] == 0.6, "wrong quantity head")
            net = QuantityNet(ck["dims"], ck["prior"], ck["config"]).cuda().eval()
            net.load_state_dict(ck["parameters"])
            center, scale = ck["targets"]
            values = []
            for a, b in zip(x.split(64), g.split(64), strict=True):
                y, _, _, _ = estimate(
                    net, a.flatten(0, 1).float(), b.flatten(0, 1).float(), center, scale
                )
                values.append((y * scale + center).clamp_min(0).unflatten(0, a.shape[:2]).mean(1).cpu())
            components.append((torch.cat(values),))
        else:
            require(ck["names"] == names, "wrong class order")
            net = PortionNet(*ck["dimensions"], ck["prevalence"], ck["config"]).cuda()
            net.load_state_dict(ck["parameters"])
            components.append(predict(net, x, g, ck["target_stats"]))
    values = [
        np.array(torch.stack(group).mean(0).cpu().tolist()) for group in zip(*components, strict=True)
    ]
    require(all(np.isfinite(v).all() for v in values), "nonfinite predictions")
    if quantity:
        return {"totals": values[0][:, :5]}
    p, m, t = values
    return dict(presence=p, mass=m, totals=t[:, :5], count=t[:, 5])


def run(loop, base, previous, features, novel, out, cfg, split="test"):
    test = split == "test"
    manifest = previous / "rgb/nutrition-test.jsonl" if test else base / "locked-rgb/nutrition-val.jsonl"
    names = read(base / "nut-neural/protocol.json")["vocabulary"]
    ids, index = visual_data(manifest, [features], split)
    old = []
    for key, name in (("features", "nut-neural"), ("large", "nut-large")):
        p = previous / f"{key}-scores.json" if test else base / name / "neural_scores.json"
        a = read(p)
        require(a["ids"] == ids and (not test or a["vocabulary"] == names), "old head misalignment")
        old.append({k: np.array(a[k]) for k in ("presence", "mass", "totals")})
    first = evaluate_heads(loop / "meal-original", index, names, False)
    delta = evaluate_heads(loop / "quant-difference", index, names, True)
    extra_ids, aug = visual_data(manifest, [features, novel], split)
    require(ids == extra_ids, "images changed")
    second = evaluate_heads(loop / "meal-extra", aug, names, False)
    blended = mix(old + [first, second], cfg["head_weights"])
    a, b = cfg["total_weights"]
    blended["totals"] = a * mix(old, [0.5, 0.5])["totals"] + b * delta["totals"]
    paths = (
        [previous / f"{k}.jsonl" for k in ("C", "D", "E", "F", "hybrid")]
        if test
        else [
            *(previous / "nutrition" / f"{k}.jsonl" for k in "CDEF"),
            previous / "visual/hybrid/best_validation_predictions.jsonl",
        ]
    )
    votes = [indexed(p) for p in paths]
    signatures = [sha(p) for p in paths]
    expected = read(previous / "nutrition.protocol.json" if test else base / "nut-multi/protocol.json")[
        "sources"
    ]
    require(signatures == expected and all(set(r) == set(ids) for r in votes), "changed votes")
    policy = {k: cfg[k] for k in ("threshold", "minimum", "vote", "portion", "shrink")}
    result = output(names, blended, ids, votes, policy)
    out.mkdir(exist_ok=False, parents=True)
    path = out / "nutrition.jsonl"
    write_jsonl(path, result)
    write_json(
        out / "protocol.json",
        dict(
            samples=len(ids),
            manifest=sha(manifest),
            sources=signatures,
            split=split,
            config=cfg,
            prediction=sha(path),
            novel={p.name: sha(p) for p in novel.glob(f"*-nutrition-{split}.pt")},
        ),
    )
    if not test:
        require(sha(path) == sha(loop / "recipes2/base_recall.jsonl"), "validation replay failed")
    print(split, len(ids), sha(path), flush=True)
