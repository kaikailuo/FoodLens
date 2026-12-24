"""Compare equal-step CE and self-critical training from the same visual Transformer."""
import argparse
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from foodlens.caption_metrics import CiderDReward
from foodlens.runtime import append_log, write_json
from foodlens.text import detokenize
from foodlens.vit_caption import ViTCaptioner
from scripts.ensemble import sha
from scripts.rgb_probe import train_rows
from scripts.vit_caption import features, language, normalize


def policy(logits):
    # Apply exactly the same support during sampling and differentiable replay.
    logits = logits.float().clone()
    logits[..., :2] = -torch.inf
    logits[..., 3] = -torch.inf
    return logits


@torch.no_grad()
def sample(model, memory, draws, limit):
    n = len(memory)
    ctx = memory.repeat(draws+1, 1, 1)
    seq = torch.ones((len(ctx), 1), dtype=torch.long, device=ctx.device)
    done = torch.zeros(len(ctx), dtype=torch.bool, device=ctx.device)
    for _ in range(limit):
        scores = policy(model(seq, ctx, last=True))
        greedy = scores[:n].argmax(1)
        draws_now = torch.multinomial(scores[n:].softmax(1), 1).flatten()
        action = torch.cat([greedy, draws_now]).masked_fill(done, 0)
        seq = torch.cat((seq, action[:, None]), 1)
        done |= action.eq(2)
        if done.all():
            break
    return seq


def advantages(rewards):
    greedy, samples = rewards[:1], rewards[1:]
    if len(samples) == 1:
        return samples - greedy
    others = (samples.sum(0) - samples)/(len(samples)-1)
    return samples - .5*(greedy+others)


def reinforce(model, memory, ids, vocab, scorer, cfg):
    seq = sample(model, memory, cfg["samples"], cfg["rollout_limit"])
    texts = [detokenize([vocab.tokens[x] for x in row if x > 3]) for row in seq.tolist()]
    scores = scorer(ids*(cfg["samples"]+1), texts)
    rewards = torch.tensor(scores, device=memory.device).reshape(-1, len(ids))
    delta = advantages(rewards).flatten()
    actions = seq[len(ids):]
    logits = policy(model(actions[:, :-1], memory.repeat(cfg["samples"], 1, 1)))
    logp = logits.log_softmax(-1).gather(-1, actions[:, 1:, None]).squeeze(-1)
    logp = logp.masked_fill(actions[:, 1:].eq(0), 0.)
    loss = -(delta * logp.sum(1)).mean() / 20.
    return loss, float(rewards[0].mean()), float(rewards[1:].mean())


def run(args):
    cfg = json.loads(args.config.read_text())
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    ids, grid, image, hashes = features(args, "train", ck["config"].get("dual_grid", False))
    if ids != ck["train_ids"] or hashes != ck["protocol"]["features"]:
        raise ValueError("training features mismatch")
    rows = train_rows(args, "caption", ids)
    vocab, names, lookup, labels, sequences = language(rows, ck["config"])
    if vocab.tokens != ck["vocab"] or lookup != ck["lookup"] or not torch.equal(names, ck["names"]):
        raise ValueError("training vocabulary mismatch")
    scorer = None
    if args.mode == "scst":
        scorer = CiderDReward(args.df, {r["id"]: [r["caption"]] for r in rows},
                              manifest_sha256=ck["protocol"]["manifest_sha256"])
    (x, z), _ = normalize(None, [grid, image], ck["stats"])
    x, z, labels, sequences = [q.to(args.device) for q in (x, z, labels, sequences)]
    model = ViTCaptioner(ck["config"], len(vocab), ck["names"], *ck["dimensions"])
    model.load_state_dict(ck["model"])
    model.to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=.01)
    generator = torch.Generator().manual_seed(cfg["seed"])
    order = torch.randperm(len(ids), generator=generator)
    if cfg["steps"]*cfg["batch"] > len(ids):
        raise ValueError("paired runs expect one partial epoch")
    protocol = dict(mode=args.mode, config=cfg, checkpoint=sha(args.checkpoint),
                    df=sha(args.df) if scorer else None, features=hashes)
    write_json(args.out/"protocol.json", protocol)
    start = time.monotonic()
    window = []
    for step, cpu_idx in enumerate(order[:cfg["steps"]*cfg["batch"]].split(cfg["batch"]), 1):
        torch.manual_seed(cfg["seed"]+step)
        idx = cpu_idx.to(args.device)
        seq = sequences[idx]
        end = int(seq.ne(0).sum(1).max())
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(seq[:, :end-1], model.memory(x[idx], z[idx], labels[idx]))
        ce = F.cross_entropy(logits.flatten(0, 1), seq[:, 1:end].flatten(), ignore_index=0,
                             label_smoothing=ck["config"]["label_smoothing"])
        loss = ce
        if scorer:
            model.eval()
            mem = model.memory(x[idx], z[idx], labels[idx])
            rl, baseline, sampled = reinforce(model, mem, [ids[i] for i in cpu_idx.tolist()], vocab, scorer, cfg)
            loss = cfg["ce_mix"]*ce + (1-cfg["ce_mix"])*rl
            window.append((baseline, sampled))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % 25 == 0 or step == cfg["steps"]:
            record = dict(step=step, last_ce=float(ce.detach()), seconds=time.monotonic()-start,
                          mean_greedy_and_sample=torch.tensor(window).mean(0).tolist() if window else None)
            print(record)
            append_log(args.out/"history.jsonl", record)
            window.clear()
    ck["model"] = model.state_dict()
    ck["continuation"] = protocol
    with (args.out/"final.pt").open("xb") as f:
        torch.save(ck, f)
    write_json(args.out/"done.json", dict(seconds=time.monotonic()-start, steps=cfg["steps"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("ce", "scst"))
    for name in ("data", "rgb", "features", "grid", "checkpoint", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/rgb/scst.json"))
    parser.add_argument("--df", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.mode == "scst" and not args.df:
        parser.error("--df requires the original training-only reward cache")
    args.out.mkdir(parents=True, exist_ok=False)
    run(args)
