#!/usr/bin/env python3
"""Replayable long-context agent compression & short-handoff benchmark harness.

Replays the exact SHA-256-verified 173-turn Marigold synthetic inventory
compression prompt and/or 5 deterministic short handoff prompts against any
OpenAI-compatible local inference server (MLX, llama.cpp, etc.).

Uses only the Python standard library.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import time
import urllib.request


SHORT_HANDOFF_PROMPTS = [
    {
        "pair": 1,
        "key_terms": ("alder", "7", "cobalt", "amber"),
        "prompt": (
            "Write a concise factual handoff note for branch Alder. "
            "Confirmed state: 7 cobalt notebooks audited; pending work: count amber folders across shelves A1-A4."
        ),
    },
    {
        "pair": 2,
        "key_terms": ("cedar", "11", "cobalt", "amber"),
        "prompt": (
            "Write a concise factual handoff note for branch Cedar. "
            "Confirmed state: 11 cobalt notebooks audited; pending work: count amber folders across shelves B1-B5."
        ),
    },
    {
        "pair": 3,
        "key_terms": ("rowan", "13", "cobalt", "amber"),
        "prompt": (
            "Write a concise factual handoff note for branch Rowan. "
            "Confirmed state: 13 cobalt notebooks audited; pending work: count amber folders across shelves C1-C6."
        ),
    },
    {
        "pair": 4,
        "key_terms": ("birch", "17", "cobalt", "amber"),
        "prompt": (
            "Write a concise factual handoff note for branch Birch. "
            "Confirmed state: 17 cobalt notebooks audited; pending work: count amber folders across shelves D1-D7."
        ),
    },
    {
        "pair": 5,
        "key_terms": ("spruce", "19", "cobalt", "amber"),
        "prompt": (
            "Write a concise factual handoff note for branch Spruce. "
            "Confirmed state: 19 cobalt notebooks audited; pending work: count amber folders across shelves E1-E8."
        ),
    },
]


def load_api_key(api_key: str | None, api_key_env: str, key_file: str | None) -> str:
    if api_key:
        return api_key.strip()
    if os.environ.get(api_key_env):
        return os.environ[api_key_env].strip()
    if key_file:
        return Path(key_file).expanduser().read_text(encoding="utf-8").strip()
    return ""


def call_completion(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    timeout: int,
    top_p: float | None = None,
    top_k: int | None = None,
) -> tuple[dict, float]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload: dict[str, object] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if top_p is not None:
        payload["top_p"] = top_p
    if top_k is not None:
        payload["top_k"] = top_k
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    elapsed = time.monotonic() - t0
    return data, elapsed


def run_long_compression(
    fixture_path: Path,
    base_url: str,
    api_key: str,
    model: str,
    max_tokens: int,
    timeout: int,
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
) -> dict:
    with gzip.open(fixture_path, "rt", encoding="utf-8") as fh:
        fixture = json.load(fh)

    prompt = fixture["hermes_prompt"]
    actual_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    expected_sha = fixture.get("hermes_prompt_sha256")
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(f"Fixture prompt SHA-256 mismatch: {actual_sha} != {expected_sha}")

    resp, wall_s = call_completion(
        base_url=base_url,
        api_key=api_key,
        model=model,
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        timeout=timeout,
        top_p=top_p,
        top_k=top_k,
    )
    choice = resp["choices"][0]
    text = choice["message"].get("content") or ""
    lower = text.lower()
    ledger_ids = sorted(set(re.findall(r"\bL-\d+\b", text)))

    return {
        "fixture": fixture.get("fixture"),
        "source_turns": len(fixture.get("turns", [])),
        "prompt_sha256": actual_sha,
        "model": model,
        "wall_seconds": round(wall_s, 3),
        "finish_reason": choice.get("finish_reason"),
        "usage": resp.get("usage", {}),
        "timings": resp.get("timings", {}),
        "output_characters": len(text),
        "distinct_ledger_ids_recalled": len(ledger_ids),
        "factual_checks": {
            "marigold": "marigold" in lower,
            "cobalt": "cobalt" in lower,
            "amber": "amber" in lower,
            "seven_cobalt_notebooks": ("seven" in lower or "7" in lower) and "cobalt" in lower,
        },
    }


def run_short_handoffs(base_url: str, api_key: str, model: str, timeout: int) -> dict:
    runs = []
    for item in SHORT_HANDOFF_PROMPTS:
        resp, wall_s = call_completion(
            base_url=base_url,
            api_key=api_key,
            model=model,
            prompt=item["prompt"],
            max_tokens=256,
            temperature=0.0,
            timeout=timeout,
        )
        choice = resp["choices"][0]
        text = (choice["message"].get("content") or "").lower()
        runs.append(
            {
                "pair": item["pair"],
                "wall_seconds": round(wall_s, 3),
                "finish_reason": choice.get("finish_reason"),
                "checks": {term: (term in text) for term in item["key_terms"]},
                "usage": resp.get("usage", {}),
                "timings": resp.get("timings", {}),
            }
        )
    walls = [r["wall_seconds"] for r in runs]
    return {
        "pairs": len(runs),
        "median_wall_seconds": round(statistics.median(walls), 3),
        "range_wall_seconds": [min(walls), max(walls)],
        "runs": runs,
    }


def main() -> int:
    default_fixture = Path(__file__).resolve().parent.parent / "fixtures" / "marigold-compression-fixture.json.gz"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18436", help="Server root URL (without /v1)")
    parser.add_argument("--model", required=True, help="Model ID served by the endpoint")
    parser.add_argument("--mode", choices=["long", "short", "all"], default="long")
    parser.add_argument("--fixture", type=Path, default=default_fixture)
    parser.add_argument("--max-tokens", type=int, default=12000)
    parser.add_argument("--temperature", type=float, default=0.0, help="Long-compression sampling temperature (default: 0.0 greedy)")
    parser.add_argument("--top-p", type=float, default=None, help="Optional top_p for long-compression sampling")
    parser.add_argument("--top-k", type=int, default=None, help="Optional top_k for long-compression sampling")
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--api-key-env", default="LOCAL_LLM_API_KEY")
    parser.add_argument("--key-file", default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    api_key = load_api_key(args.api_key, args.api_key_env, args.key_file)
    report: dict[str, object] = {"base_url": args.base_url, "model": args.model, "mode": args.mode}

    if args.mode in ("long", "all"):
        report["long_context_compression"] = run_long_compression(
            args.fixture,
            args.base_url,
            api_key,
            args.model,
            args.max_tokens,
            args.timeout,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
        )
    if args.mode in ("short", "all"):
        report["short_handoffs"] = run_short_handoffs(args.base_url, api_key, args.model, args.timeout)

    serialized = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
