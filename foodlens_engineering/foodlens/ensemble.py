"""Reference-free inference from aligned predictions. No labels or evaluation inputs."""
from collections import defaultdict
import math
from statistics import fmean, median

from .schema import TOTAL_FIELDS, assemble, canonical_items, strict_loads, validate_record
from .text import tokenize


def repeated_trigram(text):
    words = tokenize(text)
    grams = list(zip(words, words[1:], words[2:]))
    return len(set(grams)) < len(grams)


def rank_caption(rows, scores, penalty=0.03):
    """CLIP scores use 2.5 * max(0, cosine). Stable ties favor the first model."""
    if not math.isfinite(penalty) or penalty < 0:
        raise ValueError("invalid repetition penalty")
    choices = []
    for index, (row, score) in enumerate(zip(rows, scores, strict=True)):
        text = row.get("caption")
        if row.get("status", "ok") != "ok" or not isinstance(text, str) or not text.strip():
            continue
        if not math.isfinite(score):
            raise ValueError("nonfinite CLIP score")
        choices.append((score - penalty * repeated_trigram(text), -index))
    if not choices:
        return {"status": "inference_failed", "caption": "", "valid_sources": 0}
    _, negative_index = max(choices)
    winner = rows[-negative_index]
    return {"caption": winner["caption"], "status": "ok", "source_index": -negative_index,
            "valid_sources": len(choices), "truncated": bool(winner.get("truncated"))}


def fuse_records(rows, votes=None):
    """One vote per valid source, robust portions and mean meal totals."""
    if not rows or (votes is not None and (type(votes) is not int or not 1 <= votes <= len(rows))):
        raise ValueError("votes must be between 1 and the number of sources")
    records, counts = [], []
    weights = defaultdict(list)
    for row in rows:
        if row.get("status", "ok") != "ok" or row.get("truncated") or row.get("inference_error"):
            continue
        try:
            record = strict_loads(row["raw"]) if "raw" in row else row.get("record")
        except (ValueError, TypeError):
            continue
        if validate_record(record):
            continue
        records.append(record)
        merged = canonical_items(record["items"])
        counts.append(len(merged))
        for item in merged:
            weights[item["name"]].append(item["weight_g"])
    if not records:
        return {"status": "inference_failed", "raw": "", "valid_sources": 0}
    # Never enforce sum(items) == total_weight. References can omit ingredients.
    totals = [fmean(record[k] for record in records) for k in TOTAL_FIELDS]
    if votes is None:
        # Adaptive consensus. Keep strong agreement, then use the predicted
        # count to limit weak additions. Ties favor larger estimated portions.
        count = round(fmean(counts))
        ranked = sorted(weights, key=lambda n: (-len(weights[n]), -median(weights[n]), n))
        names = [n for j, n in enumerate(ranked)
                 if len(weights[n]) >= 3 or (j < count and len(weights[n]) >= 2)
                 or (j == 0 and count > 0)]
        if len(records) == 1:
            names = ranked
        items = []
        for name in names:
            support = len(weights[name])
            grams = round(median(weights[name]), 1)
            # A weakly supported item may be absent. Interpolate its conditional
            # portion with a vote-weighted estimate that includes absence as 0.
            if support <= 2:
                grams *= .5 + .5 * support / len(records)
            items.append({"name": name, "weight_g": grams})
        # The scale readings in all 2,338 training rows have whole-gram resolution.
        totals[0] = float(round(totals[0]))
    else:
        threshold = min(votes, len(records))
        items = [{"name": name, "weight_g": fmean(values)} for name, values in weights.items()
                 if len(values) >= threshold]
    return {"status": "ok", "record": assemble(items, totals), "valid_sources": len(records),
            "disagreement_empty": bool(weights and not items)}
