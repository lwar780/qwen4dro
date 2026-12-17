#!/usr/bin/env bash
# Serve Qwen4 with the baseline built-in MTP drafter, the DFlash2
# block-diffusion drafter, or vanilla no-speculation decoding (for batch-invariant
# reliability references). Only one full Qwen4 server should run on a
# 36 GB M3 Pro at a time; stop the baseline service before starting this.
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: serve_qwen4_spec.sh <baseline|dflash2|vanilla> [port] [extra llama-server args...]

Modes:
  baseline           built-in MTP drafter (--spec-type draft-mtp)
  dflash2            DFlash2 block-diffusion drafter (--spec-type draft-dflash2)
  vanilla            no speculative flags at all (reference/quality path)

Environment overrides:
  QWEN4_MODEL        target GGUF shard 1 path
  QWEN4_PLE          ngram Q8_0 PLE GGUF path
  QWEN4_DRAFTER      DFlash2 GGUF drafter path (dflash2 mode only)
  QWEN4_LORA         optional LoRA GGUF path (empty disables)
  QWEN4_CTX          context size (default 8192)
  QWEN4_NMAX         draft n-max (default 1 for baseline, 3 for dflash2,
                     or 7 for dflash2 when QWEN4_ADAPTIVE=1)
  QWEN4_ADAPTIVE=1   enable --spec-draft-adaptive (requires a patched
                     llama-server built with scripts/build_llama_cpp_adaptive.sh;
                     default dflash2 n-max becomes 7 when QWEN4_NMAX is unset)
  QWEN4_P_MIN        pass --spec-draft-p-min VALUE when non-empty (speculative modes)
  QWEN4_N_MIN        pass --spec-draft-n-min VALUE when non-empty (speculative modes)
  QWEN4_BATCH_INVARIANT=1
                     pass --batch-invariant (probes llama-server --help and fails
                     if the chosen binary does not support it)
  QWEN4_EXTRA_ARGS   optional extra llama-server flags (simple whitespace split)
  QWEN4_ALIAS        model alias (default qwen4-<mode>)
  LLAMA_SERVER       llama-server binary to exec (default: llama-server)
USAGE
}

if [[ ${1:-} == "-h" || ${1:-} == "--help" || $# -lt 1 ]]; then
  usage
  exit 0
fi

MODE=$1
if [[ $# -ge 1 ]]; then shift; fi
PORT=8092
if [[ $# -ge 1 && $1 =~ ^[0-9]+$ ]]; then
  PORT=$1
  shift
fi

case "$MODE" in
  baseline|dflash2|vanilla) ;;
  *) echo "unknown mode: $MODE (expected baseline, dflash2, or vanilla)" >&2; usage >&2; exit 2 ;;
esac

QWEN4_MODEL=${QWEN4_MODEL:-$HOME/models/qwen4-swift/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}
QWEN4_PLE=${QWEN4_PLE:-$HOME/models/qwen4/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf}
QWEN4_DRAFTER=${QWEN4_DRAFTER:-$HOME/models/qwen4/drafters/Qwen4-35B-A3B-DFlash2-hc_mean-Q8_0.gguf}
QWEN4_LORA=${QWEN4_LORA-$HOME/models/qwen4/lora/vc-omp.gguf}
QWEN4_CTX=${QWEN4_CTX:-8192}
QWEN4_ALIAS=${QWEN4_ALIAS:-qwen4-$MODE}
QWEN4_ADAPTIVE=${QWEN4_ADAPTIVE:-0}
QWEN4_BATCH_INVARIANT=${QWEN4_BATCH_INVARIANT:-0}
SERVER_BIN=${LLAMA_SERVER:-llama-server}

if [[ ! -f "$QWEN4_MODEL" ]]; then echo "missing target model: $QWEN4_MODEL" >&2; exit 3; fi
if [[ ! -f "$QWEN4_PLE" ]]; then echo "missing PLE table: $QWEN4_PLE" >&2; exit 3; fi

BATCH_ARGS=()
if [[ "$QWEN4_BATCH_INVARIANT" == "1" ]]; then
  # Probe the selected binary unless it is the echo test stub.
  if [[ "$(basename -- "$SERVER_BIN")" != "echo" ]]; then
    HELP_TEXT="$("$SERVER_BIN" --help 2>&1 || true)"
    if ! grep -q -- '--batch-invariant' <<<"$HELP_TEXT"; then
      echo "error: $SERVER_BIN does not support --batch-invariant." >&2
      echo "Use a llama-server build that exposes --batch-invariant, or unset QWEN4_BATCH_INVARIANT." >&2
      exit 4
    fi
  fi
  BATCH_ARGS+=(--batch-invariant)
fi

ADAPTIVE_ARGS=()
SPEC_ARGS=()
if [[ "$MODE" != "vanilla" ]]; then
  if [[ "$QWEN4_ADAPTIVE" == "1" ]]; then
    # Probe the selected binary unless it is the echo test stub.
    if [[ "$(basename -- "$SERVER_BIN")" != "echo" ]]; then
      HELP_TEXT="$("$SERVER_BIN" --help 2>&1 || true)"
      if ! grep -q -- '--spec-draft-adaptive' <<<"$HELP_TEXT"; then
        echo "error: $SERVER_BIN does not support --spec-draft-adaptive." >&2
        echo "Build a patched llama.cpp with scripts/build_llama_cpp_adaptive.sh and point LLAMA_SERVER at that binary." >&2
        exit 4
      fi
    fi
    ADAPTIVE_ARGS+=(--spec-draft-adaptive)
  fi

  if [[ -n "${QWEN4_P_MIN:-}" ]]; then
    ADAPTIVE_ARGS+=(--spec-draft-p-min "$QWEN4_P_MIN")
  fi
  if [[ -n "${QWEN4_N_MIN:-}" ]]; then
    ADAPTIVE_ARGS+=(--spec-draft-n-min "$QWEN4_N_MIN")
  fi

  if [[ "$MODE" == "baseline" ]]; then
    NMAX=${QWEN4_NMAX:-1}
    SPEC_ARGS=(--spec-type draft-mtp --spec-draft-n-max "$NMAX")
  else
    if [[ "$QWEN4_ADAPTIVE" == "1" ]]; then
      DEFAULT_NMAX=7
    else
      DEFAULT_NMAX=3
    fi
    NMAX=${QWEN4_NMAX:-$DEFAULT_NMAX}
    if [[ ! -f "$QWEN4_DRAFTER" ]]; then echo "missing DFlash2 drafter: $QWEN4_DRAFTER" >&2; exit 3; fi
    SPEC_ARGS=(--spec-type draft-dflash2 --spec-draft-model "$QWEN4_DRAFTER" --spec-draft-n-max "$NMAX")
  fi
  SPEC_ARGS+=("${ADAPTIVE_ARGS[@]}")
fi

ARGS=(
  -m "$QWEN4_MODEL"
  --ple "$QWEN4_PLE"
  -ngl 99 -c "$QWEN4_CTX" -np 1 --kv-unified -fa on -ctk q4_0 -ctv q4_0
  -b 4096 -ub 1024 --poll 100
  "${SPEC_ARGS[@]}"
  "${BATCH_ARGS[@]}"
  --fit on --fit-target 2048 --cache-ram 512 --cache-reuse 256
  --jinja --alias "$QWEN4_ALIAS" --host 127.0.0.1 --port "$PORT"
)

if [[ -n "$QWEN4_LORA" && -f "$QWEN4_LORA" ]]; then
  ARGS+=(--lora-scaled "$QWEN4_LORA:${QWEN4_LORA_SCALE:-1.0}")
fi

# Optional extra flags: split on whitespace; intended for simple CLI flags only.
if [[ -n "${QWEN4_EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA=(${QWEN4_EXTRA_ARGS})
  ARGS+=("${EXTRA[@]}")
fi

exec "$SERVER_BIN" "${ARGS[@]}" "$@"
