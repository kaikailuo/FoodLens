"""Train multi-output RGB kernel models and optionally combine prior image-only predictions."""
from collections import defaultdict
from statistics import median

import torch

from foodlens.ensemble import fuse_records
from foodlens.rgb import centered, kernel_ridge, micro_threshold
from foodlens.runtime import write_json, write_jsonl
from foodlens.schema import TOTAL_FIELDS, assemble, canonical_items, strict_loads, validate_record
from scripts.ensemble import indexed, sha
from scripts.rgb_probe import arguments, load_rgb, train_rows


def targets(rows, device):
    items = [canonical_items(row["target"]["items"]) for row in rows]
    names = sorted({item["name"] for group in items for item in group})
    loc = {name: i for i, name in enumerate(names)}
    n = len(names)
    y = torch.zeros(len(rows), 2*n+len(TOTAL_FIELDS))
    for j, group in enumerate(items):
        for item in group:
            k = loc[item["name"]]
            y[j, k] = 1
            y[j, n+k] = item["weight_g"]
        y[j, 2*n:] = torch.tensor([rows[j]["target"][key] for key in TOTAL_FIELDS])
    return names, y.to(device)


def kernels(pairs):
    # Center within each view using only training pixels. Mean, class token and
    # spatial descriptors have different dimensions and therefore separate norms.
    for kind in sorted({k for k, _ in pairs}):
        pooled, spatial = [], []
        for name in ("global", "mean", "grid"):
            t, q = pairs[kind, name]
            for j in range(t.shape[1]):
                x, z = centered(t[:, j].flatten(1), q[:, j].flatten(1))
                block = torch.cat((x, z)) @ x.T
                (spatial if name == "grid" else pooled).append(block)
        whole = sum(pooled)/len(pooled)
        grid = sum(spatial)/len(spatial)
        yield kind+"-global", whole
        yield kind+"-spatial", grid
        # Smooth local neighbourhoods, retaining the linear component for extrapolation.
        yield kind+"-local", .5*whole + .5*torch.exp(2.5*(whole-1))


def stack(cv, test, truth):
    """Nonnegative combination of cross-fitted regressions, separately by target type."""
    scale = truth.std(0).clamp_min(1.) if truth.shape[1] == len(TOTAL_FIELDS) else 1.
    x = torch.stack([((a - truth)/scale).flatten() for a in cv], 1)
    cov = (x.T @ x / len(x)).double()
    cov /= cov.diagonal().mean().clamp_min(1e-10)
    weights = torch.zeros(len(cv), device=x.device, dtype=torch.double, requires_grad=True)
    opt = torch.optim.LBFGS([weights], max_iter=35, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        w = weights.softmax(0)
        loss = w @ cov @ w + .003 * w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    w = weights.detach().softmax(0).float()
    return torch.stack(cv, -1) @ w, torch.stack(test, -1) @ w, w.tolist()


def rgb_predict(pairs, y, n, folds):
    cv, results, names = [], [], []
    for key, k in kernels(pairs):
        for penalty in (.08, .8):
            train, pred = kernel_ridge(k[:len(y)], k[len(y):], y, penalty, folds)
            cv.append(train)
            results.append(pred)
            names.append(f"{key}/{penalty}")
    groups = {"presence": slice(0, n), "grams": slice(n, 2*n), "totals": slice(2*n, None)}
    fitted, out, weights = {}, {}, {}
    for group, cols in groups.items():
        fitted[group], out[group], w = stack([v[:, cols] for v in cv], [v[:, cols] for v in results],
                                              y[:, cols])
        weights[group] = dict(zip(names, w, strict=True))
    threshold, f1 = micro_threshold(fitted["presence"], y[:, :n])
    counts = out["presence"].sum(1).clamp(1, n)
    p = out["presence"].clamp(0, 1)
    average = y[:, n:2*n].sum(0) / y[:, :n].sum(0).clamp_min(1)
    # Regressing zero for absence produces unconditional grams. Shrink conditional
    # estimates towards the training portion mean when visual evidence is weak.
    mass = (out["grams"].clamp_min(0) + .15 * average) / (p.clamp_min(.18) + .15)
    mass = mass.minimum(average*2.5).clamp_min(.1)
    totals = out["totals"].clamp_min(0)
    if not all(torch.isfinite(x).all() for x in (p, mass, totals)):
        raise ValueError("nonfinite nutritional prediction")
    stats = dict(folds=folds, cv_threshold=threshold, cv_micro_f1=f1, weights=weights,
                 cv_total_mse=(fitted["totals"]-y[:, 2*n:]).square().mean(0).tolist())
    return p.tolist(), mass.tolist(), totals.tolist(), counts.tolist(), stats


def support(rows):
    votes = defaultdict(list)
    for row in rows:
        if row.get("status", "ok") != "ok" or row.get("truncated") or row.get("inference_error"):
            continue
        try:
            record = strict_loads(row["raw"]) if "raw" in row else row.get("record")
        except (ValueError, TypeError):
            continue
        if not validate_record(record):
            for item in canonical_items(record["items"]):
                votes[item["name"]].append(item["weight_g"])
    return votes


def records(names, p, mass, totals, threshold, rows, predicted_count):
    best = max(range(len(names)), key=p.__getitem__)
    visual = {name: mass[j] for j, name in enumerate(names) if p[j] >= threshold or j == best}
    outputs = {}
    base = fuse_records(rows) if rows else {}
    if base.get("status") == "ok":
        votes = support(rows)
        base_record = base["record"]
        portion = {item["name"]: item["weight_g"] for item in base_record["items"]}
        blended = [.55*est + .45*base_record[k] for k, est in zip(TOTAL_FIELDS, totals, strict=True)]
        for mode, vote_weight in (("joint", .36), ("visual_plus", .18)):
            chosen = {}
            for j, name in enumerate(names):
                weights = votes.get(name, [])
                v = len(weights)/base["valid_sources"]
                score = (1-vote_weight)*p[j] + vote_weight*v
                if score >= threshold:
                    share = min(.80, .25 + .55*v) if weights else 0
                    prev = portion.get(name, median(weights) if weights else 0)
                    chosen[name] = share*prev + (1-share)*mass[j]
            for name in portion.keys()-set(names):
                chosen[name] = portion[name]
            outputs[mode] = (chosen or visual, blended)
        outputs["totals_only"] = (portion, blended)
        # Composition length is estimated from RGB and previous predictions only.
        # No forced equality between the item sum and the whole-dish weight.
        number = max(1, round(.55*predicted_count + .45*len(portion)))
        confidence = [len(votes.get(name, []))/base["valid_sources"] for name in names]
        ranking = sorted(range(len(names)), key=lambda j: -(.64*p[j] + .36*confidence[j]))
        for mode, count in (("count", number), ("balanced", max(number, len(portion)))):
            chosen = {}
            for j in ranking:
                if len(chosen) >= count and .64*p[j] + .36*confidence[j] < threshold:
                    break
                name = names[j]
                if name in votes:
                    grams = portion.get(name, median(votes[name]))
                    share = min(.85, .35+.55*confidence[j])
                    grams = share*grams + (1-share)*mass[j]
                else:
                    grams = mass[j]
                # Weak support lowers the expected portion including possible absence.
                reliability = min(1., .35 + 1.15*(.64*p[j] + .36*confidence[j]))
                chosen[name] = grams*reliability
            outputs[mode] = (chosen, blended)
        # Preserve a reliable median instead of introducing artificial decimals
        # through shrinkage when multiple image decoders agree on a portion.
        consensus = dict(outputs["balanced"][0])
        for name in consensus.keys() & portion.keys():
            if len(votes[name]) >= 3:
                consensus[name] = portion[name]
        outputs["consensus"] = (consensus, blended)
        # If the RGB heads agree on a simple plate, preserve its joint mass vector.
        strong = (len(portion) == 1 and set(portion) == set(consensus)
                  and len(votes[next(iter(portion))]) >= 4)
        outputs["adaptive"] = (consensus, [base_record[k] for k in TOTAL_FIELDS] if strong else blended)
        # Rerank disputed ingredients without automatically growing a short list.
        # Require independent evidence before increasing the number of items.
        for mode, extra in (("replace", False), ("corroborated", True)):
            selected = {}
            for j in ranking:
                name = names[j]
                if len(selected) >= max(1, len(portion)):
                    if not extra or p[j] < threshold or confidence[j] < .4:
                        continue
                selected[name] = consensus.get(name, mass[j])
            outputs[mode] = (selected, blended)
    elif rows:
        outputs.update({key: (visual, totals) for key in ("joint", "visual_plus", "totals_only", "count", "balanced", "consensus", "adaptive", "replace", "corroborated")})
    outputs["visual"] = (visual, totals)
    for mode, (items, values) in outputs.items():
        rounded = [float(round(values[0])), *values[1:]]
        record = assemble([{"name": key, "weight_g": grams} for key, grams in items.items()], rounded)
        yield mode, record


def main():
    parser = arguments()
    parser.add_argument("--sources", nargs="+", default=[])
    parser.add_argument("--folds", type=int, default=5, help="0 for leave-one-out ablation")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    train, query, pairs, hashes = load_rgb(args, "nutrition")
    rows = train_rows(args, "nutrition", train)
    names, y = targets(rows, args.device)
    p, mass, totals, counts, stats = rgb_predict(pairs, y, len(names), args.folds or None)
    sources = [indexed(path) for path in args.sources]
    signatures = [sha(path) for path in args.sources]
    if len(set(signatures)) != len(signatures) or any(set(s) != set(query) for s in sources):
        raise ValueError("sources must be distinct, with full aligned coverage")
    outputs = defaultdict(list)
    for i, key in enumerate(query):
        for mode, record in records(names, p[i], mass[i], totals[i], stats["cv_threshold"],
                                    [s[key] for s in sources], counts[i]):
            outputs[mode].append(dict(id=key, record=record, status="ok"))
    for mode, predictions in outputs.items():
        write_jsonl(args.out/f"{mode}.jsonl", predictions)
    print(stats)
    write_json(args.out/"protocol.json", dict(train=len(train), samples=len(query),
               features=hashes, sources=signatures, vocabulary=names, **stats))
    write_json(args.out/"visual_scores.json", dict(ids=query, presence=p, mass=mass, totals=totals, counts=counts))


if __name__ == "__main__":
    main()
