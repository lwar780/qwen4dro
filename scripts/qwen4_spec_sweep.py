#!/usr/bin/env python3
"""Sequentially sweep Qwen4 speculative-serving configurations.

For each config this starts ``scripts/serve_qwen4_spec.sh <mode>`` on a port,
waits for /health, runs the generic prompt suite, shuts the server down, and
records throughput, draft acceptance, per-class quality versus the in-run
fixed3 reference (or an external vanilla JSON report via --reference-json),
and a configurable quality gate.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qwen4_spec_bench import (
    DEFAULT_PROMPTS,
    DEFAULT_SUITE_PATH,
    load_prompt_entries,
    run as run_bench,
)

DEFAULT_CONFIGS = (
    "fixed3:3:0:0,"
    "fixed7:7:0:0,"
    "fixed7_p30:7:0:0.30,"
    "fixed7_p50:7:0:0.50,"
    "adaptive7:7:1:0,"
    "adaptive7_p30:7:1:0.30,"
    "adaptive7_p50:7:1:0.50"
)
BASELINE_PORT = 8092


@dataclass(frozen=True)
class Config:
    name: str
    nmax: int
    adaptive: bool
    pmin: float
    nmin: int | None = None


def parse_bool(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"invalid boolean value: {value!r}")


def parse_configs(spec: str) -> list[Config]:
    configs: list[Config] = []
    seen: set[str] = set()
    for raw in spec.split(","):
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split(":")
        if len(parts) not in (4, 5):
            raise ValueError(
                f"invalid config {raw!r}; expected name:nmax:adaptive:pmin[:nmin]"
            )
        name, nmax_s, adaptive_s, pmin_s = parts[:4]
        nmin: int | None = None
        if len(parts) == 5 and parts[4].strip():
            try:
                nmin = int(parts[4])
            except ValueError as exc:
                raise ValueError(f"invalid nmin in {raw!r}: {parts[4]!r}") from exc
            if nmin < 1:
                raise ValueError(f"nmin must be >= 1 in {raw!r}")
        name = name.strip()
        if not name:
            raise ValueError(f"config name must be non-empty: {raw!r}")
        if name in seen:
            raise ValueError(f"duplicate config name: {name}")
        try:
            nmax = int(nmax_s)
        except ValueError as exc:
            raise ValueError(f"invalid nmax in {raw!r}: {nmax_s!r}") from exc
        if nmax < 1:
            raise ValueError(f"nmax must be >= 1 in {raw!r}")
        adaptive = parse_bool(adaptive_s)
        try:
            pmin = float(pmin_s)
        except ValueError as exc:
            raise ValueError(f"invalid pmin in {raw!r}: {pmin_s!r}") from exc
        if not 0.0 <= pmin <= 1.0:
            raise ValueError(f"pmin must be between 0 and 1 in {raw!r}")
        seen.add(name)
        configs.append(Config(name=name, nmax=nmax, adaptive=adaptive, pmin=pmin, nmin=nmin))
    if not configs:
        raise ValueError("no configs provided")
    return configs


def load_reference_json(path: str) -> list[dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            obj = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"failed to load reference JSON {path}: {exc}") from exc
    results = obj.get("results") if isinstance(obj, dict) else obj
    if not isinstance(results, list) or not results:
        raise ValueError(
            f"reference JSON {path} must contain a non-empty 'results' list"
        )
    if not all(isinstance(item, dict) for item in results):
        raise ValueError(f"reference JSON {path} has non-object result entries")
    return results


def port_listening(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def health_ok(port: int, timeout: float = 1.5) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            body = resp.read().decode("utf-8", "replace").lower()
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError):
        return False
    return "ok" in body or '"status"' in body


def server_env(config: Config, base_env: dict[str, str]) -> dict[str, str]:
    env = base_env.copy()
    env["QWEN4_NMAX"] = str(config.nmax)
    env["QWEN4_ADAPTIVE"] = "1" if config.adaptive else "0"
    env["QWEN4_P_MIN"] = f"{config.pmin:g}" if config.pmin > 0.0 else ""
    env["QWEN4_N_MIN"] = str(config.nmin) if config.nmin is not None else ""
    return env


def read_log_tail(log: Any, limit: int = 3000) -> str:
    if log is None:
        return ""
    try:
        log.flush()
        log.seek(0)
        data = log.read()
    except Exception:
        return ""
    return data.decode("utf-8", "replace")[-limit:]


def terminate_server(proc: subprocess.Popen[bytes] | None, pgid: int | None, log: Any) -> str:
    if proc is not None and proc.poll() is None:
        try:
            if pgid is not None:
                os.killpg(pgid, signal.SIGTERM)
            else:
                proc.terminate()
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                if pgid is not None:
                    os.killpg(pgid, signal.SIGKILL)
                else:
                    proc.kill()
            except (ProcessLookupError, PermissionError):
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
    return read_log_tail(log)


def wait_for_health(proc: subprocess.Popen[bytes], port: int, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        code = proc.poll()
        if code is not None:
            raise RuntimeError(f"server exited early with code {code}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError):
            pass
        time.sleep(0.5)
    raise RuntimeError(f"timed out after {timeout:g}s waiting for {url}")


def _case_id(item: dict[str, Any]) -> str:
    return str(item.get("case_id") or item.get("name") or "")


def _prompt_class(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("class", "general"))
    if isinstance(item, (list, tuple)) and len(item) >= 3:
        return str(item[2])
    return "general"


def _ratio(value: float, base: float) -> float | None:
    if base <= 0:
        return None
    return round(value / base, 4)


def summarize_items(
    items: list[dict[str, Any]], ref_by_case: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    exact = 0
    similarities: list[float] = []
    draft_n = 0
    accepted = 0
    truncated = 0
    wall_speeds: list[float] = []
    server_speeds: list[float] = []
    for item in items:
        if item.get("finish_reason") == "length" or item.get("truncated"):
            truncated += 1
        ref = ref_by_case.get(_case_id(item))
        if ref is not None:
            text = item.get("text", "") or ""
            ref_text = (
                ref.get("text")
                or ref.get("content")
                or ref.get("reasoning_content")
                or ""
            )
            if text == ref_text:
                exact += 1
            similarities.append(difflib.SequenceMatcher(None, text, ref_text).ratio())
        timings = item.get("timings") or {}
        draft_n += timings.get("draft_n") or 0
        accepted += timings.get("draft_n_accepted") or 0
        wall_speeds.append(float(item.get("wall_tok_s") or 0.0))
        server_speeds.append(float(timings.get("predicted_per_second") or 0.0))
    return {
        "exact_match_count": exact,
        "prompt_count": len(items),
        "compared_count": len(similarities),
        "mean_similarity": round(sum(similarities) / len(similarities), 4) if similarities else None,
        "min_similarity": round(min(similarities), 4) if similarities else None,
        "draft_n": draft_n,
        "draft_n_accepted": accepted,
        "draft_acceptance_rate": round(accepted / draft_n, 4) if draft_n else None,
        "truncated_count": truncated,
        "avg_wall_tok_s": round(sum(wall_speeds) / len(wall_speeds), 2) if wall_speeds else 0.0,
        "avg_tok_s": round(sum(server_speeds) / len(server_speeds), 2) if server_speeds else 0.0,
    }


def aggregate_metrics(
    results: list[dict[str, Any]], ref_results: list[dict[str, Any]]
) -> dict[str, Any]:
    ref_by_case = {_case_id(item): item for item in ref_results}
    overall = summarize_items(results, ref_by_case)
    ref_overall = summarize_items(ref_results, ref_by_case)
    overall["reference_avg_wall_tok_s"] = ref_overall["avg_wall_tok_s"]
    overall["speedup_vs_ref"] = _ratio(overall["avg_wall_tok_s"], ref_overall["avg_wall_tok_s"])

    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ref_by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in results:
        by_class[str(item.get("class", "general"))].append(item)
    for item in ref_results:
        ref_by_class[str(item.get("class", "general"))].append(item)

    classes: dict[str, Any] = {}
    for class_name in sorted(by_class):
        summary = summarize_items(by_class[class_name], ref_by_case)
        ref_summary = summarize_items(ref_by_class.get(class_name, []), ref_by_case)
        summary["reference_avg_wall_tok_s"] = ref_summary["avg_wall_tok_s"]
        summary["speedup_vs_ref"] = _ratio(
            summary["avg_wall_tok_s"], ref_summary["avg_wall_tok_s"]
        )
        classes[class_name] = summary
    overall["classes"] = classes
    return overall


def evaluate_gate(metrics: dict[str, Any], args: argparse.Namespace) -> list[str]:
    reasons: list[str] = []
    mean_sim = metrics.get("mean_similarity")
    if mean_sim is None or mean_sim < args.min_mean_similarity:
        reasons.append(f"mean similarity {mean_sim} < {args.min_mean_similarity}")
    min_sim = metrics.get("min_similarity")
    if min_sim is None or min_sim < args.min_prompt_similarity:
        reasons.append(f"min prompt similarity {min_sim} < {args.min_prompt_similarity}")
    speedup = metrics.get("speedup_vs_ref")
    if speedup is None or speedup < args.min_speedup:
        reasons.append(f"overall speedup {speedup} < {args.min_speedup}")
    min_class_speedup = 1.0 - args.max_class_regression
    for class_name, class_metrics in metrics.get("classes", {}).items():
        class_speedup = class_metrics.get("speedup_vs_ref")
        if class_speedup is None or class_speedup < min_class_speedup:
            reasons.append(
                f"class {class_name} speedup {class_speedup} < {min_class_speedup:.3f}"
            )
    return reasons


def _format_rate(rate: Any) -> str:
    return f"{rate:.3f}" if isinstance(rate, (int, float)) else "-"


def _format_num(value: Any, digits: int = 4) -> str:
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "-"


def format_markdown(rows: list[dict[str, Any]], reference_name: str | None) -> str:
    lines = [
        "| config | nmax | adaptive | pmin | nmin | avg_tok_s | wall_tok_s | speedup | accepted/generated | acceptance | exact | truncated | mean_sim | min_sim | gate |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        if "error" in row:
            error_nmin = row["nmin"] if row.get("nmin") is not None else "-"
            lines.append(
                f"| {row['config']} | {row['nmax']} | {int(row['adaptive'])} | "
                f"{row['pmin']:.2f} | {error_nmin} | ERROR: {row['error']} | "
                "- | - | - | - | - | - | - | - | ERROR |"
            )
            continue
        nmin = row["nmin"] if row.get("nmin") is not None else "-"
        acc = row.get("draft_n_accepted") or 0
        gen = row.get("draft_n") or 0
        exact = row.get("exact_match_count")
        total = row.get("prompt_count", 0)
        lines.append(
            f"| {row['config']} | {row['nmax']} | {int(row['adaptive'])} | "
            f"{row['pmin']:.2f} | {nmin} | {row['avg_tok_s']:.2f} | "
            f"{row['avg_wall_tok_s']:.2f} | {_format_num(row.get('speedup_vs_ref'))} | "
            f"{acc}/{gen} | {_format_rate(row.get('draft_acceptance_rate'))} | "
            f"{exact}/{total} | {row.get('truncated_count', 0)}/{total} | "
            f"{_format_num(row.get('mean_similarity'))} | "
            f"{_format_num(row.get('min_similarity'))} | {row.get('gate_status', '-')} |"
        )

    lines.extend([
        "",
        "| config | class | exact | truncated | sim_mean | sim_min | acceptance | wall_tok_s | speedup |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        if "error" in row:
            continue
        for class_name, class_metrics in row.get("classes", {}).items():
            acc = class_metrics.get("draft_n_accepted") or 0
            gen = class_metrics.get("draft_n") or 0
            rate = round(acc / gen, 4) if gen else None
            lines.append(
                f"| {row['config']} | {class_name} | "
                f"{class_metrics.get('exact_match_count', 0)}/{class_metrics.get('prompt_count', 0)} | "
                f"{class_metrics.get('truncated_count', 0)}/{class_metrics.get('prompt_count', 0)} | "
                f"{_format_num(class_metrics.get('mean_similarity'))} | "
                f"{_format_num(class_metrics.get('min_similarity'))} | "
                f"{_format_rate(rate)} | {class_metrics.get('avg_wall_tok_s', 0.0):.2f} | "
                f"{_format_num(class_metrics.get('speedup_vs_ref'))} |"
            )
    if reference_name:
        lines.append("")
        if reference_name == "external":
            lines.append("Quality reference: external (prior JSON report).")
        else:
            lines.append(
                f"Quality reference: {reference_name} (fixed baseline, same run/suite)."
            )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8093, help="server port (default 8093)")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--thinking",
        choices=("off", "on", "default"),
        default="off",
        help="chat template thinking mode for the benchmark (default off for final-answer comparison)",
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="per-request timeout seconds")
    parser.add_argument("--startup-timeout", type=float, default=300.0, help="seconds to wait for /health")
    parser.add_argument(
        "--configs",
        default=DEFAULT_CONFIGS,
        help="comma list of name:nmax:adaptive:pmin[:nmin]",
    )
    parser.add_argument("--no-pmin", action="store_true", help="skip configs with pmin > 0")
    parser.add_argument("--no-adaptive", action="store_true", help="skip configs with adaptive enabled")
    parser.add_argument(
        "--suite",
        choices=("default", "full"),
        default="full",
        help="prompt suite: full uses scripts/qwen4_eval_prompts.json (default); default keeps the original 4 prompts",
    )
    parser.add_argument("--prompts-file", default="", help="custom JSON prompt resource (overrides --suite)")
    parser.add_argument(
        "--reference-json",
        default="",
        help="prior qwen4_spec_bench JSON report to use as the quality reference "
        "for all configs (reference name: external) instead of in-run fixed3",
    )
    parser.add_argument(
        "--mode",
        choices=("dflash2", "vanilla", "baseline"),
        default="dflash2",
        help="serve_qwen4_spec.sh mode to launch for each config (default dflash2)",
    )
    parser.add_argument("--out", default="", help="write JSON sweep report here")
    parser.add_argument(
        "--model",
        default="",
        help="API model alias (default: QWEN4_ALIAS or qwen4-<mode>)",
    )
    parser.add_argument("--serve-script", default="", help="path to serve_qwen4_spec.sh")
    parser.add_argument("--no-gate", action="store_true", help="report metrics but do not fail on gate thresholds")
    parser.add_argument("--min-mean-similarity", type=float, default=0.97)
    parser.add_argument("--min-prompt-similarity", type=float, default=0.90)
    parser.add_argument("--min-speedup", type=float, default=1.0)
    parser.add_argument("--max-class-regression", type=float, default=0.10)
    parser.add_argument(
        "--allow-baseline-port-running",
        action="store_true",
        help="skip the port 8092 baseline health check (still refuses to bind an already-listening target port)",
    )
    parser.add_argument("--dry-run", action="store_true", help="validate configs/suite/filters and print the plan")
    args = parser.parse_args()

    try:
        configs = parse_configs(args.configs)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.no_pmin:
        configs = [cfg for cfg in configs if cfg.pmin == 0.0]
    if args.no_adaptive:
        configs = [cfg for cfg in configs if not cfg.adaptive]
    if not configs:
        print("error: no configs remain after filters", file=sys.stderr)
        return 2
    if not 1 <= args.port <= 65535:
        print(f"error: invalid port {args.port}", file=sys.stderr)
        return 2
    if not 0.0 <= args.min_mean_similarity <= 1.0:
        print("error: --min-mean-similarity must be between 0 and 1", file=sys.stderr)
        return 2
    if not 0.0 <= args.min_prompt_similarity <= 1.0:
        print("error: --min-prompt-similarity must be between 0 and 1", file=sys.stderr)
        return 2
    if args.min_speedup <= 0.0:
        print("error: --min-speedup must be > 0", file=sys.stderr)
        return 2
    if not 0.0 <= args.max_class_regression <= 1.0:
        print("error: --max-class-regression must be between 0 and 1", file=sys.stderr)
        return 2

    serve_script = Path(args.serve_script) if args.serve_script else Path(__file__).resolve().parent / "serve_qwen4_spec.sh"
    env = os.environ.copy()
    model = args.model or env.get("QWEN4_ALIAS") or f"qwen4-{args.mode}"

    external_reference_results: list[dict[str, Any]] | None = None
    if args.reference_json:
        try:
            external_reference_results = load_reference_json(args.reference_json)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    try:
        if args.prompts_file:
            prompts = load_prompt_entries(args.prompts_file)
        elif args.suite == "full":
            prompts = load_prompt_entries(DEFAULT_SUITE_PATH)
        else:
            prompts = list(DEFAULT_PROMPTS)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: failed to load prompts: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        class_counts = Counter(_prompt_class(item) for item in prompts)
        print(f"Dry run: {len(configs)} config(s) sequentially on port {args.port} (model {model})")
        print(f"serve script: {serve_script}")
        print(
            f"prompts: {len(prompts)} ({', '.join(f'{k}={v}' for k, v in sorted(class_counts.items()))}); "
            f"thinking={args.thinking}"
        )
        for cfg in configs:
            cfg_env = server_env(cfg, env)
            print(
                f"  {cfg.name}: QWEN4_NMAX={cfg_env['QWEN4_NMAX']} "
                f"QWEN4_ADAPTIVE={cfg_env['QWEN4_ADAPTIVE']} "
                f"QWEN4_P_MIN={cfg_env['QWEN4_P_MIN']!r} "
                f"QWEN4_N_MIN={cfg_env['QWEN4_N_MIN']!r} "
                f"cmd={serve_script} {args.mode} {args.port}"
            )
        if external_reference_results is not None:
            ref_desc = f"external ({args.reference_json}, {len(external_reference_results)} results)"
        else:
            ref_desc = "fixed3 (same run/suite)"
        print(
            f"quality reference: {ref_desc}; gate: "
            f"mean_sim>={args.min_mean_similarity}, min_sim>={args.min_prompt_similarity}, "
            f"speedup>={args.min_speedup}, class regression<={args.max_class_regression:.0%}"
        )
        return 0

    if not serve_script.is_file():
        print(f"error: serve script not found: {serve_script}", file=sys.stderr)
        return 2

    if health_ok(BASELINE_PORT) and not args.allow_baseline_port_running:
        print(
            f"error: a server is already healthy on port {BASELINE_PORT}. "
            "Run '~/bin/qwen4 stop' first (only one Qwen4 server fits in memory).",
            file=sys.stderr,
        )
        return 1
    if port_listening(args.port):
        print(
            f"error: target port {args.port} is already listening; refusing to start another server.",
            file=sys.stderr,
        )
        return 1
    if health_ok(BASELINE_PORT) and args.allow_baseline_port_running:
        print(
            f"warning: port {BASELINE_PORT} /health still responds; continuing because "
            "--allow-baseline-port-running was set.",
            file=sys.stderr,
        )

    raw_rows: list[dict[str, Any]] = []
    failed = False

    for cfg in configs:
        if port_listening(args.port):
            print(
                f"error: target port {args.port} is listening before config {cfg.name}; aborting.",
                file=sys.stderr,
            )
            raw_rows.append({
                "config": cfg.name,
                "nmax": cfg.nmax,
                "adaptive": cfg.adaptive,
                "pmin": cfg.pmin,
                "nmin": cfg.nmin,
                "error": f"target port {args.port} is already listening",
            })
            failed = True
            break

        proc: subprocess.Popen[bytes] | None = None
        log: Any = None
        pgid: int | None = None
        try:
            log = tempfile.TemporaryFile()
            cmd = [str(serve_script), args.mode, str(args.port)]
            proc = subprocess.Popen(
                cmd,
                env=server_env(cfg, env),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            pgid = proc.pid if hasattr(os, "killpg") else None
            wait_for_health(proc, args.port, args.startup_timeout)
            report = run_bench(
                f"http://127.0.0.1:{args.port}",
                model,
                args.max_tokens,
                args.temperature,
                args.timeout,
                prompts,
                cfg.name,
                thinking=args.thinking,
            )
        except Exception as exc:  # noqa: BLE001 - report any startup/bench failure
            log_tail = terminate_server(proc, pgid, log)
            proc = None
            raw_rows.append({
                "config": cfg.name,
                "nmax": cfg.nmax,
                "adaptive": cfg.adaptive,
                "pmin": cfg.pmin,
                "nmin": cfg.nmin,
                "error": str(exc),
            })
            print(f"error: config {cfg.name} failed: {exc}", file=sys.stderr)
            if log_tail:
                print(f"--- server log tail ({cfg.name}) ---\n{log_tail}", file=sys.stderr)
            failed = True
            break
        finally:
            if proc is not None:
                terminate_server(proc, pgid, log)
            if log is not None:
                log.close()

        raw_rows.append({
            "config": cfg.name,
            "nmax": cfg.nmax,
            "adaptive": cfg.adaptive,
            "pmin": cfg.pmin,
            "nmin": cfg.nmin,
            "report": report,
        })

    successful = [row for row in raw_rows if "report" in row]
    if external_reference_results is not None:
        reference_name = "external"
        reference_results = external_reference_results
    else:
        reference_row = next((row for row in successful if row["config"] == "fixed3"), None)
        if reference_row is None and successful:
            reference_row = successful[0]
        reference_name = reference_row["config"] if reference_row is not None else None
        if reference_name and reference_name != "fixed3":
            print(
                f"warning: fixed3 not in run; using {reference_name} as quality reference.",
                file=sys.stderr,
            )
        reference_results = reference_row["report"]["results"] if reference_row is not None else None

    rows: list[dict[str, Any]] = []
    gate_failed = False
    for raw in raw_rows:
        if "error" in raw:
            rows.append(raw)
            continue
        report = raw["report"]
        row = {key: raw[key] for key in ("config", "nmax", "adaptive", "pmin", "nmin")}
        row.update({
            "avg_tok_s": report["avg_tok_s"],
            "draft_n": report["draft_n"],
            "draft_n_accepted": report["draft_n_accepted"],
            "draft_generated": report["draft_n"],
            "draft_accepted": report["draft_n_accepted"],
            "draft_acceptance_rate": report["draft_acceptance_rate"],
            "results": report["results"],
        })
        if reference_results is not None:
            metrics = aggregate_metrics(report["results"], reference_results)
            row.update({
                "avg_wall_tok_s": metrics["avg_wall_tok_s"],
                "speedup_vs_ref": metrics["speedup_vs_ref"],
                "exact_match_count": metrics["exact_match_count"],
                "truncated_count": metrics["truncated_count"],
                "prompt_count": metrics["prompt_count"],
                "mean_similarity": metrics["mean_similarity"],
                "min_similarity": metrics["min_similarity"],
                "reference_avg_wall_tok_s": metrics["reference_avg_wall_tok_s"],
                "classes": metrics["classes"],
            })
            if args.no_gate:
                row["gate_reasons"] = []
                row["gate_status"] = "SKIPPED"
            else:
                reasons = evaluate_gate(metrics, args)
                row["gate_reasons"] = reasons
                row["gate_status"] = "PASS" if not reasons else "FAIL"
                if reasons:
                    gate_failed = True
        else:
            row["truncated_count"] = report.get("truncated_count", 0)
            row["gate_status"] = "SKIPPED"
            row["gate_reasons"] = ["no reference results"]
        rows.append(row)

    print(format_markdown(rows, reference_name))
    for row in rows:
        if "error" in row:
            print(f"{row['config']}: FAIL (server/startup error: {row['error']})")
            continue
        reasons = row.get("gate_reasons") or []
        status = row.get("gate_status", "-")
        if status == "FAIL":
            print(f"{row['config']}: FAIL ({'; '.join(reasons)})")
        elif status == "PASS":
            print(f"{row['config']}: PASS")
        else:
            print(f"{row['config']}: {status}")

    payload = {
        "port": args.port,
        "model": model,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "thinking": args.thinking,
        "mode": args.mode,
        "reference_config": reference_name,
        "reference_json": args.reference_json or None,
        "gate": {
            "enabled": not args.no_gate,
            "min_mean_similarity": args.min_mean_similarity,
            "min_prompt_similarity": args.min_prompt_similarity,
            "min_speedup": args.min_speedup,
            "max_class_regression": args.max_class_regression,
        },
        "configs": rows,
        "failed": failed,
        "gate_failed": gate_failed,
    }
    if args.out:
        try:
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            print(f"Wrote JSON report to {args.out}", file=sys.stderr)
        except OSError as exc:
            print(f"error: could not write {args.out}: {exc}", file=sys.stderr)
            return 1
    return 1 if failed or gate_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
