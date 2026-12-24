"""Rerank model-generated beams by image evidence and training-only phrase agreement."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
import torch
import torch.nn.functional as F

from foodlens.ensemble import rank_caption
from foodlens.runtime import write_json, write_jsonl
from foodlens.text import tokenize
from scripts.ensemble import indexed, sha
from scripts.rgb_probe import train_rows


def read(p):
    return json.loads(p.read_text())


def lexical_matrix(texts, n, fitted=None):
    """IDF and vocabulary always come from Train. Unseen terms contribute to the norm."""
    grams = [Counter(zip(*(row[i:] for i in range(n)))) for row in texts]
    if fitted is None:
        df = Counter()
        for g in grams:
            df.update(g.keys())
        vocab = {k: (i, math.log(len(texts) / v)) for i, (k, v) in enumerate(df.items())}
        fitted = vocab, math.log(len(texts))
    vocab, unknown = fitted
    offsets, columns, values = [0], [], []
    for row in grams:
        norm = 0.0
        for gram, count in row.items():
            j, weight = vocab.get(gram, (-1, unknown))
            v = count * weight
            norm += v * v
            if j >= 0:
                columns.append(j)
                values.append(v)
        if norm > 0:
            scale = norm**-0.5
            for i in range(offsets[-1], len(values)):
                values[i] *= scale
        offsets.append(len(values))
    return csr_matrix(
        (values, columns, offsets), shape=(len(texts), len(vocab)), dtype=np.float32
    ), fitted


def neighbors(args, train, query, labels, categories):
    # Match only previously fitted training image representations.
    sims = torch.zeros(len(query), len(train))
    hashes = {}
    for kind in ("dinov2", "siglip2"):
        features = []
        for split, ids in (("train", train), (getattr(args, "split", "val"), query)):
            directory = args.test_features if split == "test" else args.base / "features"
            manifest = args.test_rgb if split == "test" else args.rgb
            path = directory / f"{kind}-caption-{split}.pt"
            cache = torch.load(path, weights_only=True, map_location="cpu")
            if (
                cache["ids"] != ids
                or cache["protocol"]["manifest_sha256"] != sha(manifest / f"caption-{split}.jsonl")
                or cache["protocol"]["kind"] != kind
            ):
                raise ValueError("mismatched embeddings")
            hashes[path.name] = sha(path)
            features.append(cache["global"][:, 0].float())
        a, b = features
        mean = a.mean(0)
        sims += 0.5 * (F.normalize(b - mean) @ F.normalize(a - mean).T)
    names = {label: i for i, label in enumerate(sorted(set(labels)))}
    prior = torch.zeros(len(query), len(names))
    for i, k in enumerate(query):
        for name, conf in zip(categories[k]["categories"], categories[k]["confidence"], strict=True):
            prior[i, names[name]] = conf
    idx = torch.tensor([names[v] for v in labels])
    sim = sims * 12 + 0.65 * prior.clamp(min=0.0001).log()[:, idx]
    scores, cols = sim.topk(40)
    weights = torch.softmax(scores, 1).numpy()
    mat = csr_matrix(
        (weights.ravel(), cols.numpy().ravel(), np.arange(len(query) + 1) * 40),
        shape=(len(query), len(train)),
        dtype=np.float32,
    )
    return mat, hashes


def rank_bundle(args, bundle, train, neighbors, query, hashes, cat_file):
    meta = read(bundle / "protocol.json")
    rank = read(bundle / "rank/protocol.json")
    paths = [bundle / f"beam-{j}.jsonl" for j in range(meta["beams"])]
    sources = [indexed(p) for p in paths]
    cosine = read(bundle / "rank/cosine.json")
    is_test = getattr(args, "split", "val") == "test"
    manifest = args.test_rgb / "caption-test.jsonl" if is_test else args.rgb / "caption-val.jsonl"
    if (
        any(list(s) != query for s in sources)
        or cosine["ids"] != query
        or rank["sources"] != [sha(p) for p in paths]
        or rank["categories"] != sha(cat_file)
        or rank["manifest"] != sha(manifest)
    ):
        raise ValueError("unaligned beam sources")
    m = len(sources)
    image = np.asarray(cosine["scores"])
    groups = [[s[k] for s in sources] for k in query]
    words = [tokenize(row.get("caption", "")) for g in groups for row in g]
    agreement = np.zeros(len(words))
    for n, share in enumerate((0.25, 0.30, 0.25, 0.20), 1):
        bank, stats = train[n]
        hypotheses, _ = lexical_matrix(words, n, stats)
        for start in range(0, len(query), 128):
            stop = min(start + 128, len(query))
            centroid = neighbors[start:stop] @ bank
            a = hypotheses[start * m : stop * m]
            b = centroid[np.repeat(np.arange(stop - start), m)]
            agreement[start * m : stop * m] += share * np.asarray(a.multiply(b).sum(1)).ravel()
    agreement = agreement.reshape(-1, m)
    # The prior only selects existing beams. It cannot insert a train caption.
    rep = []
    for w in words:
        content = [
            v
            for v in w
            if len(v) > 3
            and v not in ("with", "made", "plate", "bowl", "white", "some", "side", "served", "sauce")
        ]
        rep.append(len(content) - len(set(content)))
    rep = np.asarray(rep).reshape(-1, m)
    truncated = np.array([[r.get("truncated", False) for r in g] for g in groups])
    out = args.out / bundle.name
    out.mkdir(parents=True, exist_ok=False)
    for variant, a, b in (("language", 0.0, 1.0), ("light", 1.0, 0.15), ("balanced", 1.0, 0.40)):
        if is_test and variant != "balanced":
            continue
        scores = a * image + b * agreement - 0.012 * rep - 0.1 * truncated
        results = (
            dict(id=k, **rank_caption(g, values, penalty=0.02))
            for k, g, values in zip(query, groups, scores, strict=True)
        )
        write_jsonl(out / f"{variant}.jsonl", results)
    write_json(
        out / "protocol.json",
        dict(
            phrase_scores=agreement.tolist(),
            manifest=rank["manifest"],
            features=hashes,
            category_source=sha(cat_file),
            beams=rank["sources"],
            visual=sha(bundle / "rank/cosine.json"),
            train_captions=sha(args.rgb / "training/caption.jsonl"),
            seed_free=True,
        ),
    )


def main(args):
    args.rgb = args.base / "locked-rgb"
    is_test = getattr(args, "split", "val") == "test"
    cap = args.test_categories if is_test else args.base / "cap-text/probe/categories.jsonl"
    cats = indexed(cap)
    train = indexed(args.rgb / "caption-train.jsonl")
    query = indexed(args.test_rgb / "caption-test.jsonl" if is_test else args.rgb / "caption-val.jsonl")
    if (
        list(cats) != list(query)
        or train.keys() & query.keys()
        or any(set(v) != {"id", "image"} for v in query.values())
    ):
        raise ValueError("invalid query manifest")
    records = train_rows(args, "caption", list(train))
    matrix, hashes = neighbors(args, list(train), list(query), [x["category"] for x in records], cats)
    tokens = [tokenize(r["caption"]) for r in records]
    bank = {n: lexical_matrix(tokens, n) for n in range(1, 5)}
    for bundle in args.bundles:
        print("ranking", bundle.name, flush=True)
        rank_bundle(args, bundle, bank, matrix, list(query), hashes, cap)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--bundles", type=Path, nargs="+", required=True)
    main(p.parse_args())
