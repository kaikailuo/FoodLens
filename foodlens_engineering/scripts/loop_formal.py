"""Freeze and run the validation-selected loop policies on the archived RGB Test population."""

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as Args
import argparse
import os
import subprocess

from foodlens.runtime import write_json
from foodlens.judge import prepare_candidates
from scripts.ensemble import sha, indexed
from scripts.frozen_test import read, require, load_lock, source_files

CONFIG = Path("configs/loop/formal.json")
SELECTION = Path("../docs/experiments/validation-20261223/selection.json")


def now():
    return datetime.now(timezone.utc).isoformat()


def layout():
    return {
        k: Path(os.environ[k]).absolute()
        for k in ("N", "Z", "L", "F", "X", "R", "U", "T", "MODELS", "DATA")
    }


def freeze(loc):
    root, loop, base, old, prior, previous, scratch = [
        loc[k] for k in ("N", "L", "X", "F", "R", "U", "T")
    ]
    test = old / "test"
    cfg = read(CONFIG)
    p = read(SELECTION)
    require(sha(SELECTION) == sha(loop / "selection.json"), "different validation selection")
    require(not (root / "freeze.json").exists(), "fresh output required")
    require(p["split"] == "val" and cfg["split"] == "test", "plan mismatch")
    legacy = load_lock(test)
    inputs = {}

    def pin(path, expected=None):
        path = Path(path).absolute()
        digest = sha(path)
        require(expected is None or digest == expected, f"changed file {path.name}")
        inputs[str(path)] = digest
        return digest

    for src in (
        loop / "selection.json",
        SELECTION,
        CONFIG,
        old / "checksums.json",
        previous / "checksums.json",
        loop / "checksums.json",
    ):
        pin(src)
    for key in ("ce", "ce_reranked", "caption", "nutrition"):
        info = p["results"][key]
        for tag in ("prediction", "metrics"):
            pin(loop / info[tag], info[tag + "_sha256"])
    for path, digest in p["configs"].items():
        pin(path, digest)
    for folder in (old, previous):
        for rel, digest in read(folder / "checksums.json").items():
            pin(folder / rel, digest)
    for rel, digest in read(test / "features.json").items():
        pin(scratch / rel, digest)
    for tag in ("caption", "nutrition"):
        manifest = test / "rgb" / (tag + "-test.jsonl")
        rows = indexed(manifest)
        require(
            len(rows) == cfg[tag + "_n"] == legacy[tag]["n"]
            and all(set(v) == {"id", "image"} for v in rows.values()),
            "invalid RGB-only population",
        )
        for split in ("train", "val"):
            other = base / "locked-rgb" / f"{tag}-{split}.jsonl"
            pin(other)
            require(not set(rows).intersection(indexed(other)), "split overlap")
        seal = read(test / (tag + ".sealed.json"))
        require(
            seal["freeze"] == sha(test / "freeze.json")
            and seal["manifest"] == sha(manifest)
            and seal["metrics"] == cfg["metrics"],
            "old seal mismatch",
        )
        annotation = loc["DATA"] / (
            "caption_manifest.jsonl" if tag == "caption" else "annotations/test.jsonl"
        )
        pin(annotation, seal["annotations"])
    pin(test / "categories.jsonl", read(test / "beam/protocol.json")["categories"])
    for name, dec in cfg["decoders"].items():
        config = loop / dec["validation"] / "protocol.json"
        pin(config, read(loop / "checksums.json")[str(config.relative_to(loop))])
        protocol = read(config)
        require(
            dec["beams"] == protocol["beams"]
            and dec["penalty"] == protocol["length_penalty"]
            and protocol["threshold"] == cfg["threshold"],
            "decoder parameters changed",
        )
        weights = []
        for spec in dec["weights"]:
            where, rel = spec.split("/", 1)
            expected = p["weights"][rel] if where == "L" else p["upstream"]["X:" + rel]
            weights.append(pin(loc[where] / rel, expected))
        require(weights == [protocol["checkpoint"], *protocol["also"]], "wrong decoder sequence")
    require(
        read(loop / "reg-paired-ce/protocol.json")["mode"] == "ce"
        and len(cfg["decoders"]["ce"]["weights"]) == 1,
        "not pure CE",
    )
    train = base / "locked-rgb"
    pin(train / "training/caption.jsonl", p["data"]["caption_train"])
    pin(train / "input_hashes.json")
    original = read(loop / "phrases/mix-new/protocol.json")
    for k in ("dinov2", "siglip2"):
        name = f"{k}-caption-train.pt"
        pin(base / "features" / name, original["features"][name])
    for k in ("meal-original", "meal-extra", "quant-difference"):
        pin(loop / k / "protocol.json", read(loop / "checksums.json")[k + "/protocol.json"])
        for file in (loop / k).glob("seed-*.pt"):
            pin(file, p["weights"][k + "/" + file.name])
    recipe = read(loop / "recipes2/protocol.json")
    require(
        recipe["head_weights"] == cfg["meal"]["head_weights"]
        and recipe["total_weights"] == cfg["meal"]["total_weights"]
        and recipe["recipe"]["base_recall"]
        == dict(aux=None, aux_weight=0.0, threshold=cfg["meal"]["threshold"])
        and recipe["outputs"]["base_recall.jsonl"] == p["results"]["nutrition"]["prediction_sha256"],
        "wrong nutrition policy",
    )
    pin(base / "nut-neural/protocol.json")
    for path, digest in legacy["inputs"].items():
        if str(loc["MODELS"]) in path and any(n in path for n in ("dinov2-large", "siglip2-so400m")):
            pin(path, digest)
    judge = prior / "judge/judge.json"
    pin(judge)
    require(read(judge)["backend"] == "local", "nonlocal judge disabled")
    pin(read(judge)["qwen_config"])
    locked = test / "judge/locked.jsonl"
    require(
        sha(locked) == read(test / "judge/locked.jsonl.lock.json")["locked_manifest_sha256"]
        and len(indexed(locked)) == cfg["judge"]["n"],
        "judge population",
    )
    scripts = {str(q): sha(q) for q in source_files()}
    plan = dict(
        created_utc=now(),
        selection=sha(SELECTION),
        configuration=cfg,
        files=inputs,
        code=scripts,
        previous=sha(test / "freeze.json"),
        excluded=legacy["nutrition"]["excluded_diagnostic_ids"],
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        paths={k: str(v) for k, v in loc.items()},
    )
    root.mkdir(exist_ok=True, parents=True)
    write_json(root / "freeze.json", plan)
    with (root / "freeze.sha256").open("x") as stream:
        stream.write(sha(root / "freeze.json") + "\n")
    print(
        "Frozen",
        sha(root / "freeze.json"),
        len(inputs),
        "inputs",
        len(scripts),
        "sources",
        now(),
        flush=True,
    )


def check(loc, verify=False):
    root = loc["N"]
    require(sha(root / "freeze.json") == (root / "freeze.sha256").read_text().strip(), "changed freeze")
    plan = read(root / "freeze.json")
    require(plan["paths"] == {k: str(v) for k, v in loc.items()}, "input location changed")
    for path, digest in plan["code"].items():
        require(sha(path) == digest, f"changed code {path}")
    if verify:
        for path, digest in plan["files"].items():
            require(sha(path) == digest, f"changed input {path}")
    return plan


def seal(loc, plan, tag):
    root = loc["N"]
    cfg = plan["configuration"]
    task = "nutrition" if tag == "meal" else "caption"
    pred = root / ("meal/nutrition.jsonl" if tag == "meal" else cfg["caption_outputs"][tag])
    manifest = loc["F"] / "test/rgb" / (task + "-test.jsonl")
    expected = indexed(manifest)
    actual = indexed(pred)
    require(
        list(actual) == list(expected) and len(actual) == cfg[task + "_n"],
        "incomplete or misordered output",
    )
    lock = root / (tag + ".sealed.json")
    info = dict(
        n=len(actual),
        split="test",
        manifest=sha(manifest),
        freeze=sha(root / "freeze.json"),
        prediction=sha(pred),
        path=str(pred.relative_to(root)),
    )
    if lock.exists():
        require(all(read(lock)[k] == v for k, v in info.items()), "sealed predictions changed")
    else:
        write_json(lock, dict(**info, time_utc=now()))
    print("Sealed", tag, len(actual), info["prediction"], now(), flush=True)
    return pred


def run(stage, loc):
    if stage == "freeze":
        return freeze(loc)
    plan = check(loc, stage == "verify")
    cfg = plan["configuration"]
    root, test, loop, cache = [loc["N"], loc["F"] / "test", loc["L"], loc["T"]]
    rgb = test / "rgb"
    if stage in ("ce", "full"):
        from scripts.loop_decode import main as decode

        dec = cfg["decoders"][stage]
        paths = [loc[key] / rel for key, rel in (s.split("/", 1) for s in dec["weights"])]
        for path in paths:
            require(sha(path) == plan["files"][str(path)], "changed model")
        decode(
            Args(
                checkpoint=paths[0],
                also=paths[1:],
                features=cache / "features",
                grid=cache / "grid",
                split="test",
                rgb=rgb,
                categories=test / "categories.jsonl",
                beams=dec["beams"],
                penalty=dec["penalty"],
                out=root / stage,
            )
        )
        result = read(root / stage / "protocol.json")
        require(
            result["samples"] == cfg["caption_n"] and result["threshold"] == cfg["threshold"],
            "wrong decode",
        )
        if stage == "ce":
            seal(loc, plan, "ce")
    elif stage.startswith("rank-"):
        from scripts.loop_consensus import main as rank

        name = stage[5:]
        rank(
            Args(
                base=loc["X"],
                test_features=cache / "features",
                test_rgb=rgb,
                test_categories=test / "categories.jsonl",
                split="test",
                bundles=[root / name],
                out=root / "phrases",
            )
        )
        seal(loc, plan, "ce_ranked" if name == "ce" else "full")
    elif stage == "views":
        from scripts.loop_views import main as extract

        for k, model in (
            ("dinov2", "dinov2-large-47b73eef"),
            ("siglip2", "siglip2-so400m-patch14-384-e8e48729"),
        ):
            extract(
                Args(
                    kind=k,
                    model=loc["MODELS"] / model,
                    rgb=rgb,
                    data=loc["DATA"],
                    out=loc["Z"] / "novel",
                    test_only=True,
                    batch=cfg["meal"]["views_batch"],
                )
            )
    elif stage == "meal":
        from scripts.loop_formal_meal import run as nutrition

        nutrition(loop, loc["X"], test, cache / "large", loc["Z"] / "novel", root / "meal", cfg["meal"])
        seal(loc, plan, "meal")
    elif stage.startswith("judge-"):
        tag = stage[6:]
        require(tag in cfg["judge"]["arms"], "unplanned judge")
        pred = seal(loc, plan, tag)
        blind = root / ("judge-" + tag) / "blind"
        require(not blind.exists(), "existing judge records")
        prepare_candidates(test / "judge/locked.jsonl", [pred], blind, seed=cfg["judge"]["seed"])
    elif stage == "verify":
        for tag in (*cfg["caption_outputs"], "meal"):
            require((root / f"{tag}.sealed.json").exists(), "missing seal")
            seal(loc, plan, tag)
        print("Verified all frozen inputs and outputs", now())
    else:
        raise ValueError("unexpected stage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "freeze",
            "ce",
            "full",
            "rank-ce",
            "rank-full",
            "views",
            "meal",
            "judge-ce",
            "judge-full",
            "verify",
        ),
    )
    run(parser.parse_args().stage, layout())
