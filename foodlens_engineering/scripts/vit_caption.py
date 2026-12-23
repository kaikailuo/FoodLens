"""Fit or decode a ViT + Transformer captioner without loading any validation captions at inference."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from foodlens.runtime import append_log, write_json, write_jsonl
from foodlens.text import SPECIAL, Vocabulary, tokenize
from foodlens.training import caption_prediction
from foodlens.vit_caption import DecoderEnsemble, ViTCaptioner, beam_search
from scripts.ensemble import indexed, sha
from scripts.rgb_caption import openings
from scripts.rgb_features import FILES, SPECS
from scripts.rgb_probe import train_rows


def features(args, split, dual_grid=False):
    stem = f"caption-{split}"
    manifest = args.rgb/f"{stem}.jsonl"
    rows = indexed(manifest)
    if any(set(r) != {"id", "image"} for r in rows.values()):
        raise ValueError("expected RGB-only rows")
    hashes, blocks = {}, {}
    for kind, folder in (("dinov2", args.grid), ("siglip2", args.grid if dual_grid else args.features)):
        path = folder/f"{kind}-{stem}.pt"
        block = torch.load(path, map_location="cpu", weights_only=True)
        protocol = block["protocol"]
        if (block["ids"] != list(rows) or protocol["manifest_sha256"] != sha(manifest)
                or protocol["processor_sha256"] != FILES[kind]["preprocessor_config.json"]
                or protocol["kind"] != kind or protocol["spec"] != SPECS[kind]):
            raise ValueError("RGB cache mismatch")
        hashes[path.name] = sha(path)
        blocks[kind] = block
    grid = blocks["dinov2"]["grid"][:, 0]
    if dual_grid:
        grid = torch.cat([grid, blocks["siglip2"]["grid"][:, 0]], -1)
    if grid.shape[1] != 16:
        raise ValueError("caption decoder expects a four by four grid")
    image = torch.cat([block["global"][:, 0] for block in blocks.values()], 1)
    return list(rows), grid, image, hashes


def normalize(train, query, stats=None):
    if stats is None:
        stats = [(x.float().mean(0), x.float().std(0).clamp_min(.0001)) for x in train]
    return [(x.float()-mean)/std for x, (mean, std) in zip(query, stats, strict=True)], stats


def language(rows, cfg):
    cats = sorted({x["category"] for x in rows})
    counts = Counter(w for x in rows for w in tokenize(x["caption"]))
    names = [s.replace("_", " ") for s in cats]
    keep = {w for name in names for w in tokenize(name)}
    keep.update(w for w, count in counts.items() if count >= cfg["minimum_frequency"])
    vocab = Vocabulary([*SPECIAL, *sorted(keep)])
    names = pad_sequence([torch.tensor([0])] + [torch.tensor(vocab.encode(name)) for name in names],
                         batch_first=True)
    lookup = {name: j+1 for j, name in enumerate(cats)}
    labels = torch.tensor([lookup[x["category"]] for x in rows])
    sequences = [torch.tensor([1, *vocab.encode(x["caption"])[:cfg["max_tokens"]-1], 2]) for x in rows]
    return vocab, names, lookup, labels, pad_sequence(sequences, batch_first=True)


def train(args):
    cfg = json.loads(args.config.read_text())
    torch.manual_seed(cfg["seed"])
    ids, grid, image, hashes = features(args, "train", cfg.get("dual_grid", False))
    rows = train_rows(args, "caption", ids)
    vocab, names, lookup, labels, sequences = language(rows, cfg)
    stems = openings(rows, vocab.index)
    (x, z), stats = normalize([grid, image], [grid, image])
    dimensions = x.shape[-1], z.shape[-1]
    model = ViTCaptioner(cfg, len(vocab), names, *dimensions).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                            betas=(.9, .98), fused=args.device.startswith("cuda"))
    x, z, labels, sequences = [q.to(args.device) for q in (x, z, labels, sequences)]
    nsteps = cfg["epochs"]*math.ceil(len(ids)/cfg["batch"])
    protocol = dict(config=cfg, train=len(rows), features=hashes, vocab=len(vocab), steps=nsteps,
                    manifest_sha256=json.loads((args.rgb/"input_hashes.json").read_text())["caption"],
                    parameters=sum(p.numel() for p in model.parameters()), device=args.device,
                    precision="bf16" if args.device.startswith("cuda") else "fp32")
    write_json(args.out/"protocol.json", protocol)
    print(protocol)
    t0, step = time.monotonic(), 0
    for epoch in range(1, cfg["epochs"]+1):
        model.train()
        running = torch.zeros(2, device=args.device)
        for idx in torch.randperm(len(ids), device=args.device).split(cfg["batch"]):
            step += 1
            factor = min(1., step/cfg["warmup"])
            phase = max(0., (step-cfg["warmup"])/max(1, nsteps-cfg["warmup"]))
            lr = cfg["lr"]*factor*(.10 + .90*.5*(1+math.cos(math.pi*phase)))
            opt.param_groups[0]["lr"] = lr
            seq = sequences[idx]
            width = int(seq.ne(0).sum(1).max())
            target = seq[:, 1:width]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
                memory = model.memory(x[idx], z[idx], labels[idx])
                logits = model(seq[:, :width-1], memory)
                loss = F.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=0,
                                       label_smoothing=cfg["label_smoothing"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            ntokens = target.ne(0).sum()
            running += torch.stack([loss.detach()*ntokens, ntokens])
        record = dict(epoch=epoch, train_ce=float(running[0]/running[1]), seconds=time.monotonic()-t0,
                      peak_bytes=torch.cuda.max_memory_allocated() if args.device.startswith("cuda") else None)
        print(record)
        append_log(args.out/"history.jsonl", record)
        if epoch in cfg["save_epochs"]:
            with (args.out/f"epoch-{epoch}.pt").open("xb") as f:
                torch.save(dict(epoch=epoch, config=cfg, model=model.state_dict(), vocab=vocab.tokens,
                                dimensions=dimensions, names=names, lookup=lookup, stats=stats,
                                train_ids=ids, stems=stems, protocol=protocol), f)
            write_json(args.out/f"epoch-{epoch}.json", record)


def greedy(model, memory, forced):
    seq = torch.ones((len(memory), 1), dtype=torch.long, device=memory.device)
    done = torch.zeros(len(memory), dtype=torch.bool, device=memory.device)
    for i in range(model.cfg["max_tokens"]):
        logits = model(seq, memory, last=True).float()
        if not torch.isfinite(logits).all():
            raise ValueError("invalid token logits")
        logits[:, :2] = -torch.inf
        logits[:, 3] = -torch.inf
        if i >= 3:
            match = (seq[:, :-2] == seq[:, [-2]]) & (seq[:, 1:-1] == seq[:, [-1]])
            a, b = match.nonzero(as_tuple=True)
            logits[a, seq[a, b+2]] = -torch.inf
        token = torch.where(forced[:, i].ne(0), forced[:, i], logits.argmax(1)).masked_fill(done, 0)
        seq = torch.cat([seq, token[:, None]], dim=1)
        done |= token.eq(2)
        if done.all():
            break
    return seq.tolist()


@torch.inference_mode()
def predict(args):
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    ids, grid, image, hashes = features(args, getattr(args, "split", "val"), ck["config"].get("dual_grid", False))
    preds = indexed(args.categories)
    if (set(ids) & set(ck["train_ids"]) or preds.keys() != set(ids)
            or any(set(p) != {"id", "categories", "confidence"} for p in preds.values())):
        raise ValueError("invalid category inputs")
    (x, z), _ = normalize(None, [grid, image], ck["stats"])
    vocab = Vocabulary(ck["vocab"])
    model = ViTCaptioner(ck["config"], len(vocab), ck["names"], *ck["dimensions"])
    model.load_state_dict(ck["model"])
    model.to(args.device).eval()
    members = [(model, x, z)]
    for more in args.also:
        other = torch.load(more, map_location="cpu", weights_only=True)
        if (ck["vocab"] != other["vocab"] or ck["lookup"] != other["lookup"]
                or ck["train_ids"] != other["train_ids"] or not torch.equal(ck["names"], other["names"])):
            raise ValueError("ensemble vocabularies and training sets must agree")
        keys, grid_b, image_b, extra = features(args, getattr(args, "split", "val"), other["config"].get("dual_grid", False))
        if keys != ids:
            raise ValueError("ensemble images must agree")
        hashes.update(extra)
        (x_b, z_b), _ = normalize(None, [grid_b, image_b], other["stats"])
        member = ViTCaptioner(other["config"], len(vocab), other["names"], *other["dimensions"])
        member.load_state_dict(other["model"])
        members.append((member.to(args.device).eval(), x_b, z_b))
    if args.also:
        model = DecoderEnsemble([m[0] for m in members]).eval()
    results = ({f"beam-{j}": [] for j in range(args.beams)} if args.beams
               else {"free": [], "guided": []})
    for start in range(0, len(ids), 64):
        keys = ids[start:start+64]
        cats = [preds[k]["categories"][0] if preds[k]["confidence"][0] >= .30 else "" for k in keys]
        labels = torch.tensor([ck["lookup"].get(k, 0) for k in cats], device=args.device)
        sl = slice(start, start+len(keys))
        contexts = [m.memory(g[sl].to(args.device), v[sl].to(args.device), labels)
                    for m, g, v in members]
        memory = torch.stack(contexts, dim=1) if args.also else contexts[0]
        if args.beams:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
                beams, scores = beam_search(model, memory, args.beams)
            for key, group, values in zip(keys, beams.tolist(), scores.tolist(), strict=True):
                for j, (tokens, score) in enumerate(zip(group, values, strict=True)):
                    results[f"beam-{j}"].append(dict(id=key, score=score, **caption_prediction(tokens, vocab)))
            continue
        forced = torch.zeros((2*len(keys), ck["config"]["max_tokens"]), dtype=torch.long)
        for i, name in enumerate(cats):
            stem = ck["stems"].get(name, [])
            if stem:
                forced[len(keys)+i, :len(stem)] = torch.tensor(stem)
        seq = greedy(model, memory.repeat(2, 1, 1), forced.to(args.device))
        for j, tokens in enumerate(seq):
            key = keys[j % len(keys)]
            results["free" if j < len(keys) else "guided"].append(dict(id=key, **caption_prediction(tokens, vocab)))
    for mode, rows in results.items():
        write_jsonl(args.out/f"{mode}.jsonl", rows)
    write_json(args.out/"protocol.json", dict(samples=len(ids), checkpoint=sha(args.checkpoint),
               features=hashes, categories=sha(args.categories), threshold=.30, beams=args.beams, also=[sha(p) for p in args.also]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "predict"])
    for name in ("rgb", "features", "grid", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--config", type=Path, default=Path("configs/rgb/decoder.json"))
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--beams", type=int, choices=range(1, 11))
    p.add_argument("--also", type=Path, nargs="+", default=[])
    p.add_argument("--categories", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.also and (args.mode != "predict" or not args.beams):
        p.error("--also requires beam prediction")
    if args.mode == "train" and not args.data:
        p.error("--data required for training")
    if args.mode == "predict" and not (args.checkpoint and args.categories):
        p.error("--checkpoint and --categories required for inference")
    args.out.mkdir(parents=True, exist_ok=False)
    (train if args.mode == "train" else predict)(args)


if __name__ == "__main__":
    main()
