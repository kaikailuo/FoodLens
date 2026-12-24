"""Judge-to-judge agreement for identical candidates. Never pool shuffled and genuine inputs."""

import argparse
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from foodlens.judge import DIMENSIONS
from foodlens.runtime import write_json
from scripts.ensemble import sha
from scripts.rgb_judge_compare import read_run
from scripts.loop_judge_summary import array, paired, run as summarize


def ordinal(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.shape != y.shape or x.ndim != 1 or not len(x) or not np.isin([x, y], np.arange(1, 6)).all():
        raise ValueError("expected paired 1-5 scores")
    # Expected squared difference under independent draws from the two empirical marginals.
    expected = x.var() + y.var() + (x.mean() - y.mean()) ** 2
    return dict(
        n=len(x),
        exact=float(np.mean(x == y)),
        within_one=float(np.mean(abs(x - y) <= 1)),
        mean_absolute_gap=float(abs(x - y).mean()),
        quadratic_kappa=float(1 - np.mean((x - y) ** 2) / expected) if expected > 0 else None,
        spearman=float(spearmanr(x, y).statistic) if np.ptp(x) and np.ptp(y) else None,
    )


def compare(root):
    locations = [root, root / "panel"]
    runs = []
    for path, model in zip(locations, ("judge", "openlux"), strict=True):
        summarize(root, model, score_root=path)
        scores = {}
        for arm, groups in (("pair", ("ce", "scst")), ("negative", ("combined", "shuffled"))):
            directory = path / (model + "-" + arm)
            if sha(directory / "blind/candidates.jsonl") != sha(
                root / ("judge-" + arm) / "blind/candidates.jsonl"
            ):
                raise ValueError("different blind payloads")
            _, records = read_run(directory)
            scores.update(dict(zip(groups, records, strict=True)))
        runs.append(scores)
    ids = sorted(runs[0]["ce"])
    mats = [{k: array(g, ids) for k, g in run.items()} for run in runs]

    def compare_arm(a, b):
        return {dim: ordinal(a[:, i], b[:, i]) for i, dim in enumerate(DIMENSIONS)}

    arms = {name: compare_arm(mats[0][name], mats[1][name]) for name in mats[0]}
    gains = [m["scst"] - m["ce"] for m in mats]
    changes = paired(*gains)
    for d in changes.values():
        # A relative change is meaningless for signed differences.
        d.pop("relative")
    return dict(
        n=len(ids),
        systems=arms,
        scst_gain_external_minus_local=changes,
        note="Computed independently for each arm. Scores are from two machines, not human annotations.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("choose a fresh output")
    write_json(args.out, compare(args.root))
