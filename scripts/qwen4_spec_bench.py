#!/usr/bin/env python3
"""Benchmark and compare Qwen4 speculative-decoding servers.

Runs a small generic prompt suite against an OpenAI-compatible llama-server
endpoint and records throughput, draft acceptance, and output text. With
``--reference`` it reports exact-match and similarity against a prior JSON.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

DEFAULT_PROMPTS = [
    ("code", "Write a Python function fib(n) using iteration. Return only code."),
    ("json", "Return only valid JSON with keys name, value for a metric called tokens_per_second and value 39."),
    ("reason", "If a train travels 60 km at 30 km/h and returns at 60 km/h, what is the average speed for the whole trip? Explain briefly."),
    ("prose", "Explain in two sentences why speculative decoding preserves output quality."),
]


def post_chat(url: str, model: str, prompt: str, max_tokens: int, temperature: float, timeout: float) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc


def run(
    url: str,
    model: str,
    max_tokens: int,
    temperature: float,
    timeout: float,
    prompts: list[tuple[str, str]],
    label: str,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for name, prompt in prompts:
        started = time.time()
        data = post_chat(url, model, prompt, max_tokens, temperature, timeout)
        elapsed = time.time() - started
        message = data["choices"][0]["message"]
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or ""
        timings = data.get("timings") or {}
        results.append({
            "name": name,
            "prompt": prompt,
            "content": content,
            "reasoning_content": reasoning,
            "text": content if content else reasoning,
            "elapsed_s": round(elapsed, 3),
            "usage": data.get("usage"),
            "timings": {
                key: timings.get(key)
                for key in ("prompt_n", "prompt_per_second", "predicted_n", "predicted_per_second", "draft_n", "draft_n_accepted")
            },
        })
    speeds = [r["timings"]["predicted_per_second"] or 0.0 for r in results]
    draft_n = sum(r["timings"]["draft_n"] or 0 for r in results)
    accepted = sum(r["timings"]["draft_n_accepted"] or 0 for r in results)
    return {
        "label": label,
        "url": url,
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "results": results,
        "avg_tok_s": round(sum(speeds) / len(speeds), 2) if speeds else 0.0,
        "draft_n": draft_n,
        "draft_n_accepted": accepted,
        "draft_acceptance_rate": round(accepted / draft_n, 4) if draft_n else None,
    }


def load_reference(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        obj = json.load(fh)
    return obj.get("results", obj if isinstance(obj, list) else [])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8092", help="server base URL")
    parser.add_argument("--model", default="qwen4-davidau")
    parser.add_argument("--label", default="")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--out", default="", help="write JSON report here")
    parser.add_argument("--reference", default="", help="prior JSON report to compare against")
    parser.add_argument("--prompts-file", default="", help="JSON list of {name,prompt} objects")
    args = parser.parse_args()

    prompts = DEFAULT_PROMPTS
    if args.prompts_file:
        with open(args.prompts_file, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        prompts = [(item["name"], item["prompt"]) for item in raw]

    label = args.label or os.environ.get("QWEN4_LABEL", "spec") or "spec"
    report = run(args.url, args.model, args.max_tokens, args.temperature, args.timeout, prompts, label)

    if args.reference:
        ref = load_reference(args.reference)
        by_name = {item["name"]: item for item in ref}
        for item in report["results"]:
            prior = by_name.get(item["name"])
            if prior is None:
                continue
            a = item["text"]
            b = prior.get("text") or (prior.get("content") or prior.get("reasoning_content") or "")
            item["same_as_reference"] = a == b
            item["similarity_to_reference"] = round(difflib.SequenceMatcher(None, a, b).ratio(), 4)
        report["reference"] = args.reference

    print(f"{label}: avg_tok_s={report['avg_tok_s']} draft={report['draft_n_accepted']}/{report['draft_n']} acceptance={report['draft_acceptance_rate']}")
    for item in report["results"]:
        extra = ""
        if "same_as_reference" in item:
            extra = f" same={item['same_as_reference']} sim={item['similarity_to_reference']}"
        print(f"  {item['name']:<7} tok/s={item['timings']['predicted_per_second']} draft={item['timings']['draft_n_accepted']}/{item['timings']['draft_n']}{extra}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
    else:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
