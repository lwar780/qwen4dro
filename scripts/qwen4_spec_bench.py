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
from pathlib import Path
from typing import Any

DEFAULT_PROMPTS = [
    ("code", "Write a Python function fib(n) using iteration. Return only code."),
    ("json", "Return only valid JSON with keys name, value for a metric called tokens_per_second and value 39."),
    ("reason", "If a train travels 60 km at 30 km/h and returns at 60 km/h, what is the average speed for the whole trip? Explain briefly."),
    ("prose", "Explain in two sentences why speculative decoding preserves output quality."),
]

DEFAULT_CLASS_BY_NAME = {
    "code": "code",
    "json": "json",
    "reason": "reason",
    "prose": "prose",
}

DEFAULT_SUITE_PATH = Path(__file__).resolve().parent / "qwen4_eval_prompts.json"

_FILLER_SENTENCES = [
    "The archive records routine observations about weather, tools, and schedules.",
    "Each entry is dated and stored in a neutral log without personal details.",
    "Operators review the summary during regular maintenance windows.",
    "Small changes are noted so later readers can follow the sequence of events.",
    "The next section continues with additional background information.",
]


def _expand_generated_prompt(generated: dict[str, Any]) -> str:
    size_tokens = int(generated.get("size_tokens", 2500))
    needle = str(generated["needle"])
    question = str(generated["question"])
    words: list[str] = []
    index = 0
    target = max(size_tokens, 100)
    while len(words) < target:
        sentence = _FILLER_SENTENCES[index % len(_FILLER_SENTENCES)]
        words.extend(f"Record {index}: {sentence}".split())
        index += 1
    midpoint = len(words) // 2
    body = " ".join(words[:midpoint] + [needle] + words[midpoint:])
    return body + "\n\n" + question


def load_prompt_entries(path: str | Path) -> list[dict[str, str]]:
    """Load prompts from a JSON list or a {'prompts': [...]} resource."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if isinstance(raw, dict):
        raw = raw.get("prompts", [])
    if not isinstance(raw, list):
        raise ValueError(f"prompt resource must be a list or object with 'prompts': {path}")
    entries: list[dict[str, str]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"prompt entry {index} must be an object")
        name = str(item.get("name") or f"prompt_{index}")
        if item.get("prompt") is not None:
            prompt = str(item["prompt"])
        elif item.get("generated") is not None:
            prompt = _expand_generated_prompt(item["generated"])
        else:
            raise ValueError(f"prompt entry {name!r} needs 'prompt' or 'generated'")
        prompt_class = str(
            item.get("class")
            or item.get("prompt_class")
            or DEFAULT_CLASS_BY_NAME.get(name, "general")
        )
        entries.append({"name": name, "prompt": prompt, "class": prompt_class})
    return entries


def _normalize_prompts(prompts: list[Any]) -> list[tuple[str, str, str]]:
    normalized: list[tuple[str, str, str]] = []
    for item in prompts:
        if isinstance(item, dict):
            name = str(item["name"])
            prompt = str(item["prompt"])
            prompt_class = str(item.get("class") or DEFAULT_CLASS_BY_NAME.get(name, "general"))
        else:
            if len(item) >= 3:
                name, prompt, prompt_class = str(item[0]), str(item[1]), str(item[2])
            else:
                name, prompt = str(item[0]), str(item[1])
                prompt_class = DEFAULT_CLASS_BY_NAME.get(name, "general")
        normalized.append((name, prompt, prompt_class or "general"))
    return normalized


def post_chat(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    timeout: float,
    thinking: str = "off",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if thinking == "off":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif thinking == "on":
        payload["chat_template_kwargs"] = {"enable_thinking": True}
    elif thinking != "default":
        raise ValueError(f"invalid thinking mode: {thinking!r} (expected off, on, or default)")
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
    prompts: list[Any],
    label: str,
    repeats: int = 1,
    thinking: str = "off",
) -> dict[str, Any]:
    normalized = _normalize_prompts(prompts)
    repeat_count = max(1, int(repeats))
    results: list[dict[str, Any]] = []
    for name, prompt, prompt_class in normalized:
        for repeat_index in range(repeat_count):
            started = time.time()
            data = post_chat(url, model, prompt, max_tokens, temperature, timeout, thinking=thinking)
            elapsed = time.time() - started
            choice = data["choices"][0]
            message = choice["message"]
            finish_reason = choice.get("finish_reason")
            content = message.get("content") or ""
            reasoning = message.get("reasoning_content") or ""
            timings = data.get("timings") or {}
            usage = data.get("usage") or {}
            completion_tokens = usage.get("completion_tokens") or timings.get("predicted_n") or 0
            wall_tok_s = (
                round(float(completion_tokens) / elapsed, 2)
                if elapsed > 0 and completion_tokens
                else 0.0
            )
            case_id = name if repeat_count == 1 else f"{name}:rep{repeat_index}"
            results.append({
                "name": name,
                "case_id": case_id,
                "class": prompt_class,
                "repeat": repeat_index,
                "prompt": prompt,
                "content": content,
                "reasoning_content": reasoning,
                "text": content if content else reasoning,
                "finish_reason": finish_reason,
                "truncated": finish_reason == "length",
                "elapsed_s": round(elapsed, 3),
                "wall_tok_s": wall_tok_s,
                "usage": data.get("usage"),
                "timings": {
                    key: timings.get(key)
                    for key in ("prompt_n", "prompt_per_second", "predicted_n", "predicted_per_second", "draft_n", "draft_n_accepted")
                },
            })
    speeds = [r["timings"]["predicted_per_second"] or 0.0 for r in results]
    wall_speeds = [r["wall_tok_s"] or 0.0 for r in results]
    draft_n = sum(r["timings"]["draft_n"] or 0 for r in results)
    accepted = sum(r["timings"]["draft_n_accepted"] or 0 for r in results)
    truncated_count = sum(1 for r in results if r.get("finish_reason") == "length")
    return {
        "label": label,
        "url": url,
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "thinking": thinking,
        "results": results,
        "avg_tok_s": round(sum(speeds) / len(speeds), 2) if speeds else 0.0,
        "avg_wall_tok_s": round(sum(wall_speeds) / len(wall_speeds), 2) if wall_speeds else 0.0,
        "draft_n": draft_n,
        "draft_n_accepted": accepted,
        "draft_acceptance_rate": round(accepted / draft_n, 4) if draft_n else None,
        "truncated_count": truncated_count,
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
    parser.add_argument("--prompts-file", default="", help="JSON list of {name,prompt,class?} objects")
    parser.add_argument(
        "--suite",
        choices=("default", "full"),
        default="default",
        help="prompt suite: default keeps the original 4-prompt flow; full uses scripts/qwen4_eval_prompts.json",
    )
    parser.add_argument("--repeats", type=int, default=1, help="repeat each prompt N times")
    parser.add_argument(
        "--thinking",
        choices=("off", "on", "default"),
        default="off",
        help="chat template thinking mode: off disables enable_thinking (default), on enables it, default omits kwargs",
    )
    args = parser.parse_args()

    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.prompts_file and args.suite != "default":
        parser.error("choose at most one of --prompts-file and --suite full")

    prompts: list[Any]
    if args.prompts_file:
        prompts = load_prompt_entries(args.prompts_file)
    elif args.suite == "full":
        prompts = load_prompt_entries(DEFAULT_SUITE_PATH)
    else:
        prompts = DEFAULT_PROMPTS

    label = args.label or os.environ.get("QWEN4_LABEL", "spec") or "spec"
    report = run(
        args.url,
        args.model,
        args.max_tokens,
        args.temperature,
        args.timeout,
        prompts,
        label,
        repeats=args.repeats,
        thinking=args.thinking,
    )

    if args.reference:
        ref = load_reference(args.reference)
        by_name = {item.get("case_id", item.get("name")): item for item in ref}
        for item in report["results"]:
            key = item.get("case_id", item.get("name"))
            prior = by_name.get(key)
            if prior is None:
                prior = by_name.get(item.get("name"))
            if prior is None:
                continue
            a = item["text"]
            b = prior.get("text") or (prior.get("content") or prior.get("reasoning_content") or "")
            item["same_as_reference"] = a == b
            item["similarity_to_reference"] = round(difflib.SequenceMatcher(None, a, b).ratio(), 4)
        report["reference"] = args.reference

    print(
        f"{label}: avg_tok_s={report['avg_tok_s']} avg_wall_tok_s={report['avg_wall_tok_s']} "
        f"draft={report['draft_n_accepted']}/{report['draft_n']} acceptance={report['draft_acceptance_rate']} "
        f"truncated={report.get('truncated_count', 0)} thinking={args.thinking}"
    )
    for item in report["results"]:
        extra = ""
        if "same_as_reference" in item:
            extra = f" same={item['same_as_reference']} sim={item['similarity_to_reference']}"
        print(
            f"  {item['name']:<7} class={item.get('class', 'general'):<12} "
            f"tok/s={item['timings']['predicted_per_second']} wall_tok/s={item['wall_tok_s']} "
            f"draft={item['timings']['draft_n_accepted']}/{item['timings']['draft_n']} "
            f"finish={item.get('finish_reason')}{extra}"
        )

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
    else:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
