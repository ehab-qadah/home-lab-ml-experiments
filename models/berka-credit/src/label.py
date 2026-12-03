#!/usr/bin/env python3
"""llm_label.py — weak-supervision labeling through OpenRouter, cached once per dataset.

    python scripts/llm_label.py --rows rows.csv --text-col description \
        --spec label_spec.json --out datasets/<key>/llm_labels \
        [--dry-run] [--max-usd 2.00] [--concurrency 4] [--limit 200]

Why cache-first: the whole point is that labeling costs money and an LLM's answer is not
reproducible enough to re-buy. Every (row_text, prompt_hash) pair is stored once in
`<out>/cache.jsonl`; a rerun only labels rows that are missing, so the job is **idempotent per
dataset**. Changing the spec changes the prompt hash and therefore deliberately re-labels.

What this does NOT do: produce ground truth. Outputs are LLM inferences — weak supervision.
`labels.jsonl` records model, prompt hash and rationale on every row so the training run can
say exactly what the labels are, and the audit file exists so a human can check them.

Exit codes: 0 ok, 1 upstream/config error, 2 usage error, 3 cost cap hit (partial output kept).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import random
import sys
import time
import urllib.error
import urllib.request

DEFAULT_BASE = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash"
# USD per 1M tokens, used only for the pre-flight estimate and the running cap. Keep it
# pessimistic: an underestimate silently blows the budget.
DEFAULT_PRICE_IN = 0.14
DEFAULT_PRICE_OUT = 0.28

SYSTEM = (
    "You are a precise data-labeling function. You return JSON only, no prose outside the JSON "
    "object. If the input does not contain enough evidence for one of the allowed labels, you "
    "return the explicit abstain label rather than guessing."
)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def load_rows(path: str) -> list[dict]:
    """CSV or JSONL. CSV is read with the stdlib so the script runs on a bare slim image."""
    if path.endswith(".jsonl"):
        return [json.loads(line) for line in open(path) if line.strip()]
    import csv

    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def load_cache(path: str) -> dict[str, dict]:
    if not os.path.exists(path):
        return {}
    out = {}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        out[rec["key"]] = rec
    return out


def build_prompt(rec: dict, spec: dict, text_col: str) -> tuple[str, str]:
    """(system, user) — the prompt hash covers the spec, so a spec edit is a new labeling job."""
    labels = spec["labels"]
    parts = [
        f"Task: {spec['task']}",
        "Allowed labels (reply with exactly one key):",
    ]
    for key, desc in labels.items():
        parts.append(f"- {key}: {desc}")
    if spec.get("examples"):
        parts.append("\nExamples:")
        for ex in spec["examples"]:
            parts.append(f"  input: {ex['input']}\n  output: {json.dumps(ex['output'])}")
    parts.append(
        '\nReply with JSON of the form {"label": "<key>", "confidence": <0..1>, '
        '"rationale": "<one sentence quoting the evidence>"}.'
    )
    parts.append(f"\nRecord:\n{rec.get(text_col, '')}")
    return SYSTEM, "\n".join(parts)


def prompt_hash(spec: dict, text_col: str, system: str) -> str:
    payload = json.dumps({"spec": spec, "text_col": text_col, "system": system},
                         sort_keys=True)
    return sha(payload)


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))     # ~4 chars/token, deliberately pessimistic


def call_openrouter(base: str, key: str, model: str, system: str, user: str,
                    retries: int = 3) -> tuple[dict, dict]:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    data = json.dumps(body).encode()
    last = None
    for attempt in range(retries):
        req = urllib.request.Request(
            f"{base}/chat/completions", data=data,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                     # OpenRouter rejects the default urllib UA on some routes.
                     "User-Agent": "curl/8.5.0",
                     "HTTP-Referer": "https://mlflow.shuqba.co",
                     "X-Title": "shuqba-ml-work"},
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                payload = json.loads(resp.read())
            content = payload["choices"][0]["message"]["content"]
            return json.loads(content), payload.get("usage", {})
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}: {exc.read().decode()[:300]}"
            if exc.code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt + random.random())
                continue
            raise RuntimeError(last) from exc
        except Exception as exc:  # noqa: BLE001 — network / JSON shape
            last = f"{type(exc).__name__}: {exc}"
            time.sleep(2 ** attempt + random.random())
    raise RuntimeError(f"giving up after {retries} attempts: {last}")


def validate(answer: dict, spec: dict) -> dict:
    """Schema-check the model's answer. Never 'repair' a bad label into a good one."""
    allowed = set(spec["labels"])
    label = str(answer.get("label", "")).strip()
    if label not in allowed:
        return {"label": spec.get("abstain", "abstain"), "confidence": 0.0,
                "rationale": f"invalid label {label!r}", "invalid": True}
    try:
        conf = float(answer.get("confidence", 0.5))
    except (TypeError, ValueError):
        conf = 0.0
    return {"label": label, "confidence": max(0.0, min(1.0, conf)),
            "rationale": str(answer.get("rationale", ""))[:500], "invalid": False}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cache-first LLM labeling via OpenRouter")
    ap.add_argument("--rows", required=True, help="CSV or JSONL of rows to label")
    ap.add_argument("--text-col", default="text", help="column holding the evidence text")
    ap.add_argument("--spec", required=True, help="label spec JSON (labels, task, abstain)")
    ap.add_argument("--out", required=True, help="output dir, e.g. datasets/<key>/llm_labels")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url", default=os.environ.get("OPENROUTER_BASE_URL", DEFAULT_BASE))
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="label at most N uncached rows (0 = all)")
    ap.add_argument("--max-usd", type=float, default=2.0, help="hard cap for this run")
    ap.add_argument("--price-in", type=float, default=DEFAULT_PRICE_IN, help="USD / 1M input tok")
    ap.add_argument("--price-out", type=float, default=DEFAULT_PRICE_OUT, help="USD / 1M output tok")
    ap.add_argument("--audit-sample", type=int, default=50, help="rows written for human review")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true",
                    help="build prompts + estimate cost, make zero API calls")
    args = ap.parse_args(argv)

    spec = json.load(open(args.spec))
    if "labels" not in spec or not spec["labels"]:
        print("spec must define a non-empty 'labels' map", file=sys.stderr)
        return 2
    rows = load_rows(args.rows)
    os.makedirs(args.out, exist_ok=True)
    cache_path = os.path.join(args.out, "cache.jsonl")
    cache = load_cache(cache_path)

    phash = prompt_hash(spec, args.text_col, SYSTEM)
    todo = []
    for i, row in enumerate(rows):
        text = str(row.get(args.text_col, ""))
        key = sha(f"{phash}|{text}")
        if key not in cache:
            todo.append((i, key, text, row))
    if args.limit:
        todo = todo[: args.limit]

    est_in = sum(estimate_tokens(build_prompt(r, spec, args.text_col)[1]) for _, _, _, r in todo)
    est_out = 40 * len(todo)
    est_usd = (est_in * args.price_in + est_out * args.price_out) / 1_000_000
    print(f"[label] rows={len(rows):,} cached={len(rows) - len(todo):,} to_label={len(todo):,}")
    print(f"[label] model={args.model} prompt_hash={phash}")
    print(f"[label] estimate ~{est_in:,} in / ~{est_out:,} out tok = ~${est_usd:.4f} "
          f"(cap ${args.max_usd:.2f})")

    if args.dry_run:
        if todo:
            _, user = build_prompt(todo[0][3], spec, args.text_col)
            print("[label] dry run — first prompt below, zero API calls made")
            print("-" * 70)
            print(user[:1500])
            print("-" * 70)
        return 0
    if not todo:
        print("[label] nothing to do — cache already covers every row for this prompt hash")
    if est_usd > args.max_usd:
        print(f"[label] estimate exceeds cap; rerun with --max-usd or --limit", file=sys.stderr)
        return 3

    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if todo and not key:
        print("OPENROUTER_API_KEY not set (mount the platform env file; never inline it)",
              file=sys.stderr)
        return 1

    spent = 0.0
    written = 0
    failures = 0

    def work(item):
        _, cache_key, text, row = item
        system, user = build_prompt(row, spec, args.text_col)
        answer, usage = call_openrouter(args.base_url, key, args.model, system, user)
        checked = validate(answer, spec)
        cost = (usage.get("prompt_tokens", 0) * args.price_in
                + usage.get("completion_tokens", 0) * args.price_out) / 1_000_000
        rec = {"key": cache_key, "text": text, "row_index": row.get("row_id"),
               "model": args.model, "prompt_hash": phash, "label": checked["label"],
               "confidence": checked["confidence"], "rationale": checked["rationale"],
               "invalid": checked["invalid"], "usd": round(cost, 6),
               "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        return item[0], rec, cost

    with open(cache_path, "a") as sink:
        with cf.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futures = {pool.submit(work, t): t for t in todo}
            for fut in cf.as_completed(futures):
                try:
                    _, rec, cost = fut.result()
                except Exception as exc:  # noqa: BLE001 — one row must not kill the job
                    failures += 1
                    print(f"[label] row failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                    continue
                sink.write(json.dumps(rec) + "\n")
                sink.flush()
                cache[rec["key"]] = rec
                written += 1
                spent += cost
                if spent > args.max_usd:
                    print(f"[label] cost cap ${args.max_usd:.2f} reached at ${spent:.4f}; "
                          f"partial output kept", file=sys.stderr)
                    for f in futures:
                        f.cancel()
                    break

    # Materialise the full label set in row order so training never has to join by hand.
    labels = []
    for i, row in enumerate(rows):
        text = str(row.get(args.text_col, ""))
        rec = cache.get(sha(f"{phash}|{text}"))
        if rec is None:
            continue
        labels.append({**({"row_id": row["row_id"]} if "row_id" in row else {"row_index": i}),
                       "label": rec["label"], "confidence": rec["confidence"],
                       "rationale": rec["rationale"], "model": rec["model"],
                       "prompt_hash": rec["prompt_hash"], "invalid": rec["invalid"]})
    with open(os.path.join(args.out, "labels.jsonl"), "w") as fh:
        for rec in labels:
            fh.write(json.dumps(rec) + "\n")

    rng = random.Random(args.seed)
    sample = rng.sample(labels, min(args.audit_sample, len(labels))) if labels else []
    with open(os.path.join(args.out, "audit_sample.csv"), "w") as fh:
        fh.write("row_id,label,confidence,rationale,human_label,agree\n")
        for rec in sample:
            rid = rec.get("row_id", rec.get("row_index"))
            fh.write(f"{rid},{rec['label']},{rec['confidence']:.3f},"
                     f"\"{rec['rationale'].replace(chr(34), chr(39))}\",,\n")

    invalid = sum(1 for rec in labels if rec["invalid"])
    zero_conf = sum(1 for rec in labels if rec["confidence"] == 0.0)
    summary = {"rows": len(rows), "labelled": len(labels), "new_this_run": written,
               "failures": failures, "invalid": invalid, "confidence_zero": zero_conf,
               "spent_usd": round(spent, 6), "model": args.model, "prompt_hash": phash,
               "labels": spec["labels"], "kind": "llm_weak_supervision",
               "caveat": ("labels are LLM inferences, not ground truth — audit_sample.csv is "
                          "the check, and the training run must log model + prompt_hash")}
    json.dump(summary, open(os.path.join(args.out, "label_report.json"), "w"), indent=2)
    print(f"[label] wrote {len(labels):,} labels, {written:,} new, {failures} failed, "
          f"{invalid} invalid, ${spent:.4f} spent")
    print(f"[label] audit {len(sample)} rows -> {args.out}/audit_sample.csv")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
