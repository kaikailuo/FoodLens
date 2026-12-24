"""Match initial weighted policy/CE gradient norm ratios using training images only."""
import argparse
from dataclasses import asdict, replace
from functools import partial
from itertools import islice
import math
from pathlib import Path
from statistics import median

import torch

from foodlens import training as t
from foodlens.runtime import write_json


def norm(loss, params):
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    if any(g is None for g in grads):
        raise RuntimeError("missing policy gradient in a caption parameter")
    return torch.stack([g.float().square().sum() for g in grads]).sum().sqrt().item()


def matched_weight(target_ratio, unweighted_ratio):
    if not all(math.isfinite(x) and x > 0 for x in (target_ratio, unweighted_ratio)):
        raise ValueError("gradient ratios must be positive and finite")
    return target_ratio / (target_ratio + unweighted_ratio)


def calibrate(args):
    c = t.load_train_config(args.config)
    if (c.method != "scst" or c.family != "B" or c.samples_per_image != 1 or c.accumulation != 1
            or c.category_loss_weight or not c.paired_sampling or c.unfreeze_layer4_epoch is not None
            or not c.model["frozen_backbone"] or not 0 < c.scst_weight < 1 or args.batches < 1):
        raise ValueError("requires a frozen, paired single-sample B configuration and positive batch count")
    torch.set_num_threads(c.threads)
    t.seed_everything(c.seed)
    device, _ = t.runtime(c.device, c.precision, c.deterministic)
    train = t.CaptionManifestDataset(args.manifest, args.data_root, split="train")
    source, vocab, checkpoint = t.restore_model(args.initialize)
    manifest_hash = t.sha256(args.manifest)
    if checkpoint["metadata"]["input_hashes"]["manifest"] != manifest_hash:
        raise ValueError("initialization manifest mismatch")
    # Match the paired trainer's model construction and RNG use, without optimizer updates.
    model = t.build_model(c.family, len(vocab), c.model, loading=True)
    model.load_state_dict(source.state_dict())
    model.to(device).train()
    reward = t.CiderDReward(args.df_cache, {r["id"]: [r["caption"]] for r in train.rows},
                            manifest_sha256=manifest_hash)
    collate = partial(t.collate_caption, vocab=vocab, max_tokens=c.max_tokens)
    params = [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith("visual.")]
    arms = {"scst1": ("scst", 1), "scst4": ("scst", 4), "rloo4": ("rloo", 4)}
    records = []
    for step, cpu in enumerate(islice(t._loader(train, collate, c, train=True), args.batches)):
        batch = t.to_device(cpu, device)
        # Preserve the trainer's CE-first autocast scope and probe one graph at a time.
        with t.autocast(device, c.precision):
            ce = t.token_loss(model(batch["images"], batch["inputs"]), batch["targets"])
            row = {"step": step + 1, "ce": norm(ce, params)}
            for name, (method, k) in arms.items():
                with torch.random.fork_rng(devices=[0] if device.type == "cuda" else []):
                    torch.manual_seed(c.seed + 900000 + step)
                    loss, _ = t.scst_loss(model, batch["images"], batch["ids"], reward, vocab=vocab,
                                         max_tokens=c.max_tokens, samples_per_image=k, method=method)
                row[name] = norm(loss, params)
        print(row, flush=True)
        records.append(row)
    if len(records) != args.batches:
        raise ValueError("insufficient training batches")
    ratios = {name: median(r[name] / r["ce"] for r in records) for name in arms}
    target = ratios["scst1"] * c.scst_weight / (1 - c.scst_weight)
    weights = {name: matched_weight(target, ratio) for name, ratio in ratios.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "calibration.json", dict(split="train", seed=c.seed, batch_size=c.batch_size,
               manifest=manifest_hash, initial_checkpoint=t.sha256(args.initialize), df=t.sha256(args.df_cache),
               norms=records, median_ratios=ratios, target=target, weights=weights))
    for name in ("scst4", "rloo4"):
        variant = replace(c, method=arms[name][0], samples_per_image=4, scst_weight=weights[name])
        write_json(args.out / f"{name}_matched.json", asdict(variant))
    print("target", target, "weights", weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("data-root", "manifest", "df-cache", "initialize", "config", "out"):
        parser.add_argument("--" + opt, type=Path, required=True)
    parser.add_argument("--batches", type=int, default=16)
    calibrate(parser.parse_args())
