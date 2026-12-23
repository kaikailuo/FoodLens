"""Pair frozen scores by image. Compare real vs shuffled captions also by identical text."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

from foodlens.data import read_jsonl
from foodlens.judge import DIMENSIONS
from foodlens.runtime import write_json
from scripts.ensemble import sha
from scripts.loop_negative import rotate
from scripts.rgb_compare import samples, score_delta
from scripts.rgb_judge_compare import read_run


def read(p):
    return json.loads(p.read_text())


def array(group, ids):
    if set(group) != set(ids) or any(r["status"] != "ok" for r in group.values()):
        raise ValueError("incomplete paired judgment")
    mat = np.asarray([[group[i]["scores"][k]["score"] for k in DIMENSIONS] for i in ids], float)
    if not np.isin(mat, np.arange(1, 6)).all():
        raise ValueError("invalid score")
    return mat


def paired(left, right):
    diff = right - left
    draws = np.concatenate([w @ diff / len(diff) for w in samples(len(diff))])
    ci = np.quantile(draws, [0.025, 0.975], axis=0).T
    result = {}
    for j, name in enumerate(DIMENSIONS):
        d = diff[:, j]
        result[name] = dict(
            **score_delta(left[:, j].mean(), right[:, j].mean(), ci[j].tolist()),
            win=int(sum(d > 0)),
            tie=int(sum(d == 0)),
            loss=int(sum(d < 0)),
        )
    return result


def verify_blind(root, paths):
    mapping = sorted(read(root / "blind/private_mapping.json"), key=lambda r: r["source_index"])
    if [m["predictions_sha256"] for m in mapping] != [sha(p) for p in paths]:
        raise ValueError("source mapping changed")
    source = {
        m["candidate_id"]: {r["id"]: r["caption"] for r in read_jsonl(p)}
        for m, p in zip(mapping, paths, strict=True)
    }
    for row in read_jsonl(root / "blind/candidates.jsonl"):
        if source[row["candidate_id"]][row["image_id"]] != row["caption"]:
            raise ValueError("candidate text changed")


def run(root, provider, base=None, score_root=None):
    pair, negative = [(score_root or root) / (provider + "-" + k) for k in ("pair", "negative")]
    signature, ab = read_run(pair)
    other, cd = read_run(negative)
    if signature != other or len(ab) != 2 or len(cd) != 2:
        raise ValueError("judge settings or arms differ")
    paths = [root / f"decoded-{m}/beam-0.jsonl" for m in ("ce", "scst")]
    final = root / "phrases/mix-new/balanced.jsonl"
    shuffled = root / "judge-negative/shuffled.jsonl"
    verify_blind(pair, paths)
    verify_blind(negative, [final, shuffled])
    ids = sorted(ab[0])
    assignment = read(root / "judge-negative/assignment.json")
    if len(ids) != 60 or assignment["mapping"] != rotate(ids) or assignment["locked"] != signature[0]:
        raise ValueError("negative control changed")
    source = {r["id"]: r["caption"] for r in read_jsonl(final)}
    if {r["id"]: r["caption"] for r in read_jsonl(shuffled)} != {
        i: source[j] for i, j in assignment["mapping"].items()
    }:
        raise ValueError("negative control captions differ")
    inv = {v: k for k, v in assignment["mapping"].items()}
    arms = dict(zip(("ce", "scst", "combined", "shuffled"), ab + cd, strict=True))
    if base is not None:
        old, prior = read_run(base / "judge-final")
        if old != signature or len(prior) != 1:
            raise ValueError("different previous judge protocol")
        arms["prior"] = prior[0]
    mat = {k: array(g, ids) for k, g in arms.items()}
    contrasts = {
        "ce_to_scst": paired(mat["ce"], mat["scst"]),
        "shuffled_to_real_by_image": paired(mat["shuffled"], mat["combined"]),
        "shuffled_to_real_by_text": paired(
            array(arms["shuffled"], [inv[k] for k in ids]), mat["combined"]
        ),
    }
    if "prior" in mat:
        contrasts["prior_to_combined"] = paired(mat["prior"], mat["combined"])
    refs = {
        "ce": root / "decoded-ce/top.json",
        "scst": root / "decoded-scst/top.json",
        "combined": final.with_suffix(".json"),
    }
    correlations = {}
    for name, path in refs.items():
        report = read(path)
        cider = np.asarray([report["per_sample"][i]["CIDEr-D"] for i in ids])
        correlations[name] = {
            key: float(spearmanr(cider, mat[name][:, j]).statistic)
            if np.ptp(mat[name][:, j]) and np.ptp(cider)
            else None
            for j, key in enumerate(DIMENSIONS)
        }
    return dict(
        images=len(ids),
        locked_sha256=signature[0],
        backend=signature[1],
        bootstrap=5000,
        seed=42,
        means={k: dict(zip(DIMENSIONS, v.mean(0).tolist(), strict=True)) for k, v in mat.items()},
        comparisons=contrasts,
        cider_spearman=correlations,
        note="Descriptive paired intervals. One fixed permutation couples images. No human labels.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--base", type=Path)
    p.add_argument("--score-root", type=Path)
    p.add_argument("--provider", choices=("judge", "openlux"), default="judge")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("choose a fresh output")
    write_json(a.out, run(a.root, a.provider, a.base, a.score_root))
