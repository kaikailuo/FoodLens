"""Complete two locked validation queues with a common spending ledger and bounded retries.

Every request has a durable reservation before it leaves the process. Credit only the
unused part of *successful* calls with documented usage at conservative ceiling prices.
Unsuccessful and interrupted attempts keep their full reservation. First valid scores win.
"""

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import json
from pathlib import Path
import shutil
import time

from PIL import Image
from foodlens.data import read_jsonl, safe_image_path
from foodlens.judge import RUBRIC, RUBRIC_VERSION, parse_scores
from foodlens.runtime import write_json, write_jsonl
from scripts import loop_openlux as api
from scripts.ensemble import sha
from scripts.loop_judge_summary import run as summarize

PARTS = ("pair", "negative")
RATE_INPUT = api.INPUT_USD_PER_M
RATE_OUTPUT = api.OUTPUT_USD_PER_M
MAX_ATTEMPTS = 300
MAX_PER_ID = 3


def read(p):
    return read_jsonl(p) if p.is_file() else []


def preflight(root):
    locked = root / "lock/locked.jsonl"
    rows = {}
    for arm in PARTS:
        directory = root / ("judge-" + arm) / "blind"
        queue = api.check_queue(locked, directory / "candidates.jsonl")
        if len(queue) != 120:
            raise ValueError("expected two 120-item queues")
        rows.update({(arm, r["sample_id"]): r for r in queue})
    if len(rows) != 240 or len(rows) * api.RESERVE > api.BUDGET:
        raise ValueError("population changed")
    return rows


def usage_cost(record, price_in=RATE_INPUT, price_out=RATE_OUTPUT):
    x = record["details"]
    a, b = x["prompt_tokens"], x["completion_tokens"]
    if (
        not 0 < a <= api.INPUT_LIMIT
        or not 0 < b <= api.OUTPUT_LIMIT
        or not x["model"].startswith(api.MODEL)
    ):
        raise ValueError("unexpected usage")
    return (a * price_in + b * price_out) / 1e6


def audit(root, folder, rows):
    counts = Counter()
    valid = {}
    charged = 0.0

    def consume(key, r):
        nonlocal charged
        if key not in rows or key in valid:
            raise ValueError("unknown or already successful sample")
        counts[key] += 1
        charged += api.RESERVE
        if r is not None and r["status"] == "ok":
            if any(rows[key][k] != r[k] for k in ("image_id", "sample_id", "candidate_id")):
                raise ValueError("wrong source record")
            parse_scores(json.dumps(r["scores"]))
            charged += usage_cost(r) - api.RESERVE
            valid[key] = r

    for arm in PARTS:
        p = root / ("openlux-" + arm)
        ledger = read(p / "attempts.jsonl")
        raw = read(p / "scores.jsonl")
        if ledger:
            stamp = json.loads((p / "queue.json").read_text())
            if (
                stamp["candidate_sha256"] != sha(root / ("judge-" + arm) / "blind/candidates.jsonl")
                or stamp["model"] != api.MODEL
            ):
                raise ValueError("pilot does not match locked queue")
        if len(raw) > len(ledger):
            raise ValueError("unaccounted pilot records")
        for j, item in enumerate(ledger):
            consume((arm, item["sample_id"]), raw[j] if j < len(raw) else None)
    attempts = read(folder / "attempts.jsonl")
    results = read(folder / "results.jsonl")
    index = {r["attempt"]: r for r in results}
    if (
        len(results) != len(index)
        or set(index) - set(range(len(attempts)))
        or [x["attempt"] for x in attempts] != list(range(len(attempts)))
    ):
        raise ValueError("invalid request ledger")
    for j, r in enumerate(attempts):
        response = index.get(j)
        if response and (response["arm"], response["sample_id"]) != (r["arm"], r["sample_id"]):
            raise ValueError("mismatched request")
        consume((r["arm"], r["sample_id"]), None if response is None else response["record"])
    if charged > api.BUDGET or sum(counts.values()) > MAX_ATTEMPTS:
        raise ValueError("reservation exceeded")
    return counts, valid, charged, len(attempts)


def query(key, im, row):
    record = {k: row[k] for k in ("sample_id", "candidate_id", "image_id")}
    try:
        with Image.open(im) as image:
            body = api.request_body(image, row["caption"])
        return api.request_score(key, body, record)
    except Exception as exc:
        message = str(exc)
        code = "invalid_reply"
        if message.startswith("OpenLux HTTP ") and message[13:].isdigit():
            code = "http_" + message[13:]
        elif message in (
            "usage guard triggered",
            "unexpected backend or finish reason",
            "reject unexpected response",
        ):
            code = "guard"
        elif message in {
            "OpenLux " + v
            for v in (
                "URLError",
                "TimeoutError",
                "JSONDecodeError",
                "UnicodeDecodeError",
                "ConnectionResetError",
                "RemoteDisconnected",
                "IncompleteRead",
                "SSLError",
                "ConnectionError",
                "BadStatusLine",
            )
        }:
            code = message[8:]
        return dict(**record, status="backend_failed", diagnostic=code, scores=None)


def complete(root, data, send=False, workers=3):
    if not 1 <= workers <= 3:
        raise ValueError("invalid concurrency")
    rows = preflight(root)
    folder = root / "panel"
    folder.mkdir(exist_ok=True)
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signatures = {p: sha(root / ("judge-" + p) / "blind/candidates.jsonl") for p in PARTS}
        stamp = folder / "freeze.json"
        if not stamp.exists():
            write_json(stamp, signatures)
        if json.loads(stamp.read_text()) != signatures:
            raise ValueError("changed queue")
        counts, valid, total, n = audit(root, folder, rows)
        print(
            "Verified",
            len(rows),
            "already valid",
            len(valid),
            "attempts",
            sum(counts.values()),
            "reserve",
            round(total, 6),
            flush=True,
        )
        credential = api.credential()
        if not send:
            return
        if not credential:
            raise RuntimeError("credential unavailable")
        if api.MODEL not in {x.get("id") for x in api.fetch("/v1/models", credential)["data"]}:
            raise RuntimeError("model unavailable")
        rates = api.check_rates(api.fetch("/api/pricing"))
        write_json(
            folder / "guard.json",
            dict(
                budget_usd=api.BUDGET,
                attempts_limit=MAX_ATTEMPTS,
                per_sample_limit=MAX_PER_ID,
                model=api.MODEL,
                **rates,
            ),
        )
        todo = deque(k for k in rows if k not in valid and counts[k] < MAX_PER_ID)
        running = {}
        halted = False
        consecutive = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while running or (todo and not halted):
                # Inspect results of two serial requests before enabling parallel work.
                width = 1 if len(valid) < 3 else workers
                while not halted and todo and len(running) < width:
                    if total + api.RESERVE > api.BUDGET or sum(counts.values()) >= MAX_ATTEMPTS:
                        halted = True
                        break
                    k = todo.popleft()
                    if counts[k] >= MAX_PER_ID or k in valid:
                        raise ValueError("duplicate dispatch")
                    image = safe_image_path(data, rows[k]["image"])
                    api.append(
                        folder / "attempts.jsonl",
                        dict(attempt=n, arm=k[0], sample_id=k[1], reserve_usd=api.RESERVE),
                    )
                    counts[k] += 1
                    total += api.RESERVE
                    running[pool.submit(query, credential, image, rows[k])] = (k, n)
                    n += 1
                if not running:
                    break
                for job in wait(running, return_when=FIRST_COMPLETED).done:
                    k, j = running.pop(job)
                    record = job.result()
                    api.append(
                        folder / "results.jsonl",
                        dict(attempt=j, arm=k[0], sample_id=k[1], record=record),
                    )
                    if record["status"] == "ok":
                        valid[k] = record
                        total += usage_cost(record) - api.RESERVE
                        consecutive = 0
                        if len(valid) <= 3 or len(valid) % 10 == 0:
                            print(
                                "valid",
                                len(valid),
                                "attempts",
                                sum(counts.values()),
                                "reserved USD",
                                round(total, 6),
                                flush=True,
                            )
                    else:
                        err = record["diagnostic"]
                        print("Issue", j, err, flush=True)
                        consecutive += 1
                        if (
                            err
                            in (
                                "guard",
                                "http_400",
                                "http_401",
                                "http_403",
                                "http_402",
                                "http_404",
                                "http_413",
                            )
                            or consecutive >= 5
                        ):
                            halted = True
                        elif counts[k] < MAX_PER_ID:
                            todo.append(k)
                            if err == "http_429" or consecutive > 1:
                                time.sleep(5)
        counts, valid, charged, _ = audit(root, folder, rows)
        price = sum(
            usage_cost(r, rates["catalog_max_input_per_m"], rates["catalog_max_output_per_m"])
            for r in valid.values()
        )
        report = dict(
            total_attempts=sum(counts.values()),
            valid=len(valid),
            planned=len(rows),
            unsuccessful_or_interrupted=sum(counts.values()) - len(valid),
            local_reservation_usd=charged,
            tokens={
                k: sum(x["details"][k] for x in valid.values())
                for k in ("prompt_tokens", "completion_tokens")
            },
            successful_usd_at_catalog_max=price,
            model=api.MODEL,
            **rates,
        )
        write_json(folder / "usage.json", report)
        print("Accounting", report, flush=True)
        if len(valid) != len(rows):
            raise RuntimeError("incomplete evaluation, retained partial records")
        for part in PARTS:
            dest = folder / ("openlux-" + part)
            dest.mkdir(exist_ok=True)
            if not (dest / "blind").exists():
                shutil.copytree(root / ("judge-" + part) / "blind", dest / "blind")
            write_jsonl(dest / "scores.jsonl", (valid[k] for k in rows if k[0] == part))
            write_json(
                dest / "scores.jsonl.protocol.json",
                dict(
                    candidates_sha256=signatures[part],
                    backend={"provider": "OpenLux", "model": api.MODEL, "temperature": 0},
                    rubric=RUBRIC,
                    protocol=RUBRIC_VERSION,
                    samples=120,
                    counts={"ok": 120},
                ),
            )
        write_json(root / "evidence/openlux.json", summarize(root, "openlux", score_root=folder))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "data"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--send", action="store_true")
    complete(**vars(p.parse_args()))
