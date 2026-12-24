"""Compare trusted local FoodLens checkpoints against the initial ResNet18."""
import argparse
import json
from pathlib import Path

import torch


def compare(state, initial):
    modules = ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4")
    expected = {k: v for k, v in initial.items()
                if k.split(".")[0] in modules and not k.endswith("num_batches_tracked")}
    actual = {}
    for key, value in state.items():
        if key.startswith("visual.features.") and not key.endswith("num_batches_tracked"):
            index, suffix = key.removeprefix("visual.features.").split(".", 1)
            actual[modules[int(index)] + "." + suffix] = value
    if not expected or actual.keys() != expected.keys():
        raise ValueError("backbone does not match reference ResNet18")
    return {"compared": len(actual), "changed": sorted(k for k in actual if not torch.equal(actual[k], expected[k]))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("checkpoints", type=Path, nargs="+", help="trusted FoodLens training checkpoints only")
    args = parser.parse_args()
    initial = torch.load(args.initial, weights_only=True, map_location="cpu")
    for path in args.checkpoints:
        saved = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
        print(json.dumps({"path": str(path), "step": saved["step"], **compare(saved["model"], initial)}))
