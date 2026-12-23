"""Reference-free, budgeted OpenLux evaluation of an existing locked validation queue.

The environment value is sent only in an HTTPS authorization header. A network failure stops
the run. All attempts count toward the local reservation, with no automatic retries.
"""

import argparse
import base64
from collections import Counter
import io
import json
import os
from pathlib import Path
import urllib.error
import urllib.request

from PIL import Image
from foodlens.data import read_jsonl, safe_image_path
from foodlens.judge import RUBRIC, RUBRIC_VERSION, judge_prompt, parse_scores, validate_candidates
from foodlens.runtime import write_json
from scripts.ensemble import sha, indexed

ORIGIN = "https://api.openlux.ai"
MODEL = "gpt-4.1-mini"
MAX_CALLS = 240
INPUT_LIMIT = 4096
OUTPUT_LIMIT = 512
INPUT_USD_PER_M = 1.0
OUTPUT_USD_PER_M = 4.0
RESERVE = (INPUT_LIMIT * INPUT_USD_PER_M + OUTPUT_LIMIT * OUTPUT_USD_PER_M) / 1e6
BUDGET = 1.50


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def credential():
    return next(
        (
            os.environ[name].strip()
            for name in ("Openlux_API_KEY", "OPENLUX_API_KEY", "OpenLux_API_KEY")
            if os.environ.get(name, "").strip()
        ),
        None,
    )


def fetch(endpoint, key=None, body=None):
    if endpoint not in ("/api/pricing", "/v1/models", "/v1/chat/completions"):
        raise ValueError("unexpected endpoint")
    try:
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = "Bearer " + key
        req = urllib.request.Request(
            ORIGIN + endpoint, headers=headers, data=None if body is None else json.dumps(body).encode()
        )
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=65) as response:
            return json.load(response)
    except urllib.error.HTTPError as err:
        raise RuntimeError("OpenLux HTTP " + str(err.code)) from None
    except Exception as err:
        raise RuntimeError("OpenLux " + type(err).__name__) from None


def check_rates(catalog):
    matches = [m for m in catalog["data"] if m.get("model_name") == MODEL]
    if len(matches) != 1 or matches[0]["quota_type"] != 0:
        raise ValueError("cannot validate token pricing")
    entry = matches[0]
    # Conservative bound on all listed routes. Do not assume the lowest public group.
    rates = [float(catalog["group_ratio"][g]) for g in entry["enable_groups"]]
    input_rate = 2 * float(entry["model_ratio"]) * max(rates)
    output_rate = input_rate * float(entry["completion_ratio"])
    if not (0 < input_rate <= INPUT_USD_PER_M and 0 < output_rate <= OUTPUT_USD_PER_M):
        raise ValueError("price guard triggered")
    return {"catalog_max_input_per_m": input_rate, "catalog_max_output_per_m": output_rate}


def request_body(image, caption):
    prompt = judge_prompt(caption)
    if len(prompt.encode()) > 2200:
        raise ValueError("prompt exceeds reservation")
    image = image.convert("RGB")
    image.thumbnail((640, 640))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=92)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return dict(
        model=MODEL,
        temperature=0,
        max_tokens=OUTPUT_LIMIT,
        response_format={"type": "json_object"},
        messages=[
            dict(
                role="user",
                content=[
                    dict(type="image_url", image_url={"url": "data:image/jpeg;base64," + encoded}),
                    dict(type="text", text=prompt),
                ],
            )
        ],
    )


def check_queue(locked, candidates):
    lock = json.loads(Path(str(locked) + ".lock.json").read_text())
    manifest = indexed(locked)
    if len(manifest) != 60 or sha(locked) != lock["locked_manifest_sha256"]:
        raise ValueError("expected 60 preselected images")
    meta = json.loads((candidates.parent / "protocol.json").read_text())
    if (
        meta["candidates_sha256"] != sha(candidates)
        or meta["locked_manifest_sha256"] != sha(locked)
        or meta["rubric"] != RUBRIC
        or meta["version"] != RUBRIC_VERSION
    ):
        raise ValueError("blind queue changed")
    rows = read_jsonl(candidates)
    validate_candidates(rows)
    pairs = {(r["candidate_id"], r["image_id"]) for r in rows}
    systems = {k for k, _ in pairs}
    if (
        not rows
        or len(rows) > MAX_CALLS
        or len(pairs) != len(rows)
        or len(rows) * RESERVE > BUDGET
        or len({r["sample_id"] for r in rows}) != len(rows)
        or pairs != {(k, i) for k in systems for i in manifest}
    ):
        raise ValueError("incomplete queue or over budget")
    for row in rows:
        if (
            row["status"] != "ready"
            or manifest[row["image_id"]]["image"] != row["image"]
            or len(judge_prompt(row["caption"]).encode()) > 2200
        ):
            raise ValueError("invalid blind candidate")
    return rows


def append(path, row):
    with path.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def chargeable(queue, ledger):
    done = {r["sample_id"] for r in ledger}
    if len(done) != len(ledger) or not done <= {r["sample_id"] for r in queue}:
        raise ValueError("request ledger mismatch")
    if len(queue) > MAX_CALLS or len(queue) * RESERVE > BUDGET:
        raise ValueError("budget exceeded")
    return [r for r in queue if r["sample_id"] not in done]


def request_score(key, body, record):
    reply = fetch("/v1/chat/completions", key, body)
    usage = reply["usage"]
    tokens = [int(usage[k]) for k in ("prompt_tokens", "completion_tokens")]
    if not (0 < tokens[0] <= INPUT_LIMIT and 0 < tokens[1] <= OUTPUT_LIMIT):
        raise RuntimeError("usage guard triggered")
    choice = reply["choices"][0]
    if choice["finish_reason"] != "stop" or not str(reply.get("model", "")).startswith(MODEL):
        raise RuntimeError("unexpected backend or finish reason")
    raw = choice["message"]["content"]
    if key in raw or key in str(reply["model"]):
        raise RuntimeError("reject unexpected response")
    scores = parse_scores(raw)
    record.update(
        scores=scores,
        status="ok",
        protocol=RUBRIC_VERSION,
        details=dict(prompt_tokens=tokens[0], completion_tokens=tokens[1], model=reply["model"]),
    )
    return record


def run(args):
    import fcntl

    rows = check_queue(args.locked, args.candidates)
    key = credential()
    stamp = dict(
        model=MODEL,
        candidate_sha256=sha(args.candidates),
        samples=len(rows),
        reserve_usd=RESERVE * len(rows),
        max_calls=MAX_CALLS,
        local_budget_usd=BUDGET,
        send_requested=args.send,
        credential_available=bool(key),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        src = args.out / "queue.json"
        if src.exists() and json.loads(src.read_text())["candidate_sha256"] != stamp["candidate_sha256"]:
            raise ValueError("choose the original blind queue")
        if not src.exists():
            write_json(src, stamp)
        ledger = args.out / "attempts.jsonl"
        result = args.out / "scores.jsonl"
        logs = read_jsonl(ledger) if ledger.exists() else []
        existing = read_jsonl(result) if result.exists() else []
        pending = chargeable(rows, logs)
        status = dict(**stamp, attempts=len(logs), remaining=len(pending), reason="dry_run")
        if not key or not args.send:
            if not key:
                status["reason"] = "credential_unavailable"
            write_json(args.out / "preflight.json", status)
            print(json.dumps(status))
            return
        if (
            len(logs) != len(existing)
            or [x["sample_id"] for x in logs] != [x["sample_id"] for x in existing]
            or any(x["status"] != "ok" for x in existing)
        ):
            raise RuntimeError("interrupted or invalid attempt, no further automatic spending")
        if pending:
            if MODEL not in {x.get("id") for x in fetch("/v1/models", key)["data"]}:
                raise RuntimeError("model unavailable for this key")
            status.update(check_rates(fetch("/api/pricing")))
            status["reason"] = "ready"
            write_json(args.out / "preflight.json", status)
        limit = getattr(args, "max_new", None)
        if limit is not None and not 1 <= limit <= MAX_CALLS:
            raise ValueError("invalid run limit")
        for row in pending[:limit]:
            with Image.open(safe_image_path(args.data, row["image"])) as im:
                body = request_body(im, row["caption"])
            record = {k: row[k] for k in ("image_id", "sample_id", "candidate_id")}
            append(ledger, dict(sample_id=row["sample_id"], reserve_usd=RESERVE))
            try:
                request_score(key, body, record)
            except Exception as err:
                # Only fixed diagnostic codes may be saved. Never include response bodies.
                diagnostic = "request_failed"
                if isinstance(err, RuntimeError):
                    if str(err) in (
                        "usage guard triggered",
                        "unexpected backend or finish reason",
                        "reject unexpected response",
                    ):
                        diagnostic = str(err)
                    elif str(err).startswith("OpenLux HTTP ") and str(err)[13:].isdigit():
                        diagnostic = "http_" + str(err)[13:]
                if isinstance(err, (KeyError, ValueError, TypeError, IndexError)):
                    diagnostic = "invalid_reply"
                append(
                    result,
                    dict(
                        **record,
                        status="backend_failed",
                        scores=None,
                        error_type=type(err).__name__,
                        diagnostic=diagnostic,
                    ),
                )
                raise RuntimeError("OpenLux stopped, inspect non-secret request status") from None
            append(result, record)
            existing.append(record)
            if len(existing) == 3 or len(existing) % 20 == 0:
                print("validated", len(existing), "reserved USD", len(existing) * RESERVE, flush=True)
        status.update(
            attempts=len(existing),
            remaining=len(rows) - len(existing),
            reason="complete" if len(existing) == len(rows) else "limited",
        )
        write_json(args.out / "preflight.json", status)
        if len(existing) < len(rows):
            return
        write_json(
            str(result) + ".protocol.json",
            dict(
                candidates_sha256=sha(args.candidates),
                backend={"provider": "OpenLux", "model": MODEL, "temperature": 0},
                rubric=RUBRIC,
                protocol=RUBRIC_VERSION,
                samples=len(existing),
                counts=dict(Counter(r["status"] for r in existing)),
                reserved_usd=len(existing) * RESERVE,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("locked", "candidates", "data", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--send", action="store_true")
    p.add_argument("--max-new", type=int, help="stop after this many fresh requests, keeping the ledger")
    run(p.parse_args())
