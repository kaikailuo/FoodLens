"""Average late CE checkpoints of one supervised run to form a single model."""

import argparse
from pathlib import Path
import torch
from scripts.ensemble import sha


def average(inputs, out):
    if len(inputs) < 2 or len({p.resolve().parent for p in inputs}) != 1:
        raise ValueError("provide multiple snapshots of one training run")
    states = [torch.load(p, map_location="cpu", weights_only=True) for p in inputs]
    state = states[-1]
    epochs = [r["epoch"] for r in states]
    if epochs != sorted(set(epochs)):
        raise ValueError("use distinct chronological snapshots")
    for item in states:
        if (
            any(item[k] != state[k] for k in ("config", "dimensions", "vocab", "train_ids", "lookup"))
            or not torch.equal(item["names"], state["names"])
            or item["model"].keys() != state["model"].keys()
        ):
            raise ValueError("incompatible snapshots")
    for key, v in state["model"].items():
        tensors = [x["model"][key] for x in states]
        if torch.is_floating_point(v):
            value = torch.stack(tensors).mean(0)
            if not torch.isfinite(value).all():
                raise ValueError("non-finite average")
            state["model"][key] = value
        elif any(not torch.equal(v, t) for t in tensors):
            raise ValueError("incompatible buffers")
    state["averaged_snapshots"] = {p.name: sha(p) for p in inputs}
    with out.open("xb") as f:
        torch.save(state, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    average(**vars(p.parse_args()))
