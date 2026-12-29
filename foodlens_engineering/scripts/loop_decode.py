"""Beam decoding across checkpoints with different hidden widths but the same vocabulary."""

import argparse
import math
from pathlib import Path

import torch

from foodlens.runtime import write_json, write_jsonl
from foodlens.text import Vocabulary
from foodlens.training import caption_prediction
from foodlens.vit_caption import DecoderEnsemble, ViTCaptioner, beam_search
from scripts.ensemble import indexed, sha
from scripts.vit_caption import features, normalize


def category_hint(pred, margin=0.0):
    conf = pred["confidence"]
    if not 0 <= margin <= 1 or (margin and len(conf) < 2):
        raise ValueError("need a valid margin and Top-2 confidences")
    if conf[0] < .30 or (margin and conf[0] - conf[1] < margin):
        return ""
    return pred["categories"][0]


class MixedWidth(DecoderEnsemble):
    def forward(self, ids, memory, *, last=False):
        widths = [m.cfg["width"] for m in self.models]
        parts = memory.split(widths, dim=-1)
        logp = [
            m(ids, ctx, last=last).float().log_softmax(-1)
            for m, ctx in zip(self.models, parts, strict=True)
        ]
        return torch.logsumexp(torch.stack(logp), dim=0) - math.log(len(logp))


@torch.inference_mode()
def main(args):
    if not 1 <= args.beams <= 10 or not 0.5 <= args.penalty <= 1.4:
        raise ValueError("invalid beam parameters")
    members, hashes = [], {}
    args.out.mkdir(exist_ok=False, parents=True)
    preds = indexed(args.categories)
    for path in [args.checkpoint, *args.also]:
        state = torch.load(path, map_location="cpu", weights_only=True)
        keys, g, z, digests = features(
            args, getattr(args, "split", "val"), state["config"].get("dual_grid", False)
        )
        if not members:
            first, ids = state, keys
            if (
                set(keys) & set(state["train_ids"])
                or list(preds) != keys
                or any(set(p) != {"id", "categories", "confidence"} for p in preds.values())
            ):
                raise ValueError("invalid classification input")
        if (
            keys != ids
            or any(first[n] != state[n] for n in ("train_ids", "vocab", "lookup"))
            or not torch.equal(first["names"], state["names"])
        ):
            raise ValueError("incompatible language model")
        vocab = Vocabulary(state["vocab"])
        (x, y), _ = normalize(None, [g, z], state["stats"])
        model = ViTCaptioner(state["config"], len(vocab), state["names"], *state["dimensions"])
        model.load_state_dict(state["model"])
        members.append((model.cuda().eval(), x, y))
        hashes[str(path.name) + str(len(members))] = digests
    ensemble = MixedWidth([m[0] for m in members]).eval()
    results = [[] for _ in range(args.beams)]
    for start in range(0, len(ids), 64):
        sl = slice(start, start + 64)
        batch = ids[sl]
        cats = [category_hint(preds[k], getattr(args, "margin", 0.)) for k in batch]
        labels = torch.tensor([first["lookup"].get(name, 0) for name in cats], device="cuda")
        context = torch.cat(
            [model.memory(x[sl].cuda(), y[sl].cuda(), labels) for model, x, y in members], -1
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            seq, score = beam_search(ensemble, context, args.beams, length_penalty=args.penalty)
        for key, group, values in zip(batch, seq.tolist(), score.tolist(), strict=True):
            for rows, tokens, p in zip(results, group, values, strict=True):
                rows.append(dict(id=key, score=p, **caption_prediction(tokens, vocab)))
    for j, rows in enumerate(results):
        write_jsonl(args.out / f"beam-{j}.jsonl", rows)
    write_json(
        args.out / "protocol.json",
        dict(
            samples=len(ids),
            threshold=0.30,
            **({"margin": args.margin} if getattr(args, "margin", 0.) else {}),
            beams=args.beams,
            checkpoint=sha(args.checkpoint),
            also=[sha(p) for p in args.also],
            features=hashes,
            categories=sha(args.categories),
            length_penalty=args.penalty,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("features", "grid", "rgb", "checkpoint", "categories", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--also", type=Path, nargs="+", default=[])
    parser.add_argument("--beams", type=int, default=5)
    parser.add_argument("--penalty", type=float, default=0.85)
    parser.add_argument("--margin", type=float, default=0.)
    main(parser.parse_args())
