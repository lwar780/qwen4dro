#!/usr/bin/env bash
# Build a patched llama-server with DFlash2 adaptive draft length support
# (--spec-draft-adaptive, from llama.cpp PR 565) and batch-invariant execution
# (--batch-invariant, from llama.cpp PR 32081) on top of a pinned llama.cpp
# commit that already carries --spec-draft-p-min / --spec-draft-n-min.
set -euo pipefail

PINNED_COMMIT=1579b02545274244eb159d204218d8dfab37baf0
REPO_URL=${LLAMA_REPO_URL:-https://github.com/unslothai/llama.cpp.git}
SRC_DIR=${LLAMA_ADAPTIVE_SRC:-$HOME/src/llama.cpp-adaptive}
BUILD_DIR=${LLAMA_ADAPTIVE_BUILD:-$SRC_DIR/build}
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PATCH_FILE=${LLAMA_ADAPTIVE_PATCH:-$SCRIPT_DIR/../patches/llama-cpp-dflash2-adaptive.patch}
BATCH_INVARIANT_PATCH_FILE=${LLAMA_BATCH_INVARIANT_PATCH:-$SCRIPT_DIR/../patches/llama-cpp-batch-invariant.patch}

usage() {
  cat <<'USAGE'
Usage: build_llama_cpp_adaptive.sh [--help]

Fetches the pinned llama.cpp source (if absent), applies the DFlash2 adaptive
draft patch followed by the batch-invariant patch, and builds the llama-server
target with CMake/Ninja and Metal on Apple Silicon. Prints the resulting binary
path.

Environment overrides:
  LLAMA_ADAPTIVE_SRC           source checkout (default: $HOME/src/llama.cpp-adaptive)
  LLAMA_ADAPTIVE_BUILD         CMake build directory (default: $LLAMA_ADAPTIVE_SRC/build)
  LLAMA_ADAPTIVE_PATCH         adaptive patch file (default: ../patches/llama-cpp-dflash2-adaptive.patch)
  LLAMA_BATCH_INVARIANT_PATCH  batch-invariant patch file (default: ../patches/llama-cpp-batch-invariant.patch)
  LLAMA_REPO_URL               llama.cpp git remote (default: https://github.com/unslothai/llama.cpp.git)
  LLAMA_BUILD_JOBS             parallel build jobs (default: detected CPU count)

Pinned llama.cpp commit:
  1579b02545274244eb159d204218d8dfab37baf0 (v1.1.1, includes PR 25246 flags)
USAGE
}

case "${1:-}" in
  "")
    ;;
  -h|--help)
    usage
    exit 0
    ;;
  *)
    echo "error: unknown argument: $1" >&2
    usage >&2
    exit 2
    ;;
esac

for tool in git cmake ninja; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "error: required tool not found in PATH: $tool" >&2
    exit 1
  fi
done

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "error: this script builds the Apple Silicon Metal llama-server and must run on macOS" >&2
  exit 1
fi

for patch_file in "$PATCH_FILE" "$BATCH_INVARIANT_PATCH_FILE"; do
  if [[ ! -f "$patch_file" ]]; then
    echo "error: patch file not found: $patch_file" >&2
    exit 1
  fi
done

if [[ -z "${LLAMA_BUILD_JOBS:-}" ]]; then
  if command -v sysctl >/dev/null 2>&1; then
    LLAMA_BUILD_JOBS=$(sysctl -n hw.ncpu 2>/dev/null || echo 4)
  else
    LLAMA_BUILD_JOBS=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
  fi
fi

if [[ ! -d "$SRC_DIR/.git" ]]; then
  if [[ -d "$SRC_DIR" && -n "$(ls -A "$SRC_DIR" 2>/dev/null)" ]]; then
    echo "error: $SRC_DIR exists but is not a git checkout" >&2
    exit 1
  fi
  mkdir -p "$SRC_DIR"
  git -C "$SRC_DIR" init -q
fi

if ! git -C "$SRC_DIR" remote get-url origin >/dev/null 2>&1; then
  git -C "$SRC_DIR" remote add origin "$REPO_URL"
fi

if ! git -C "$SRC_DIR" cat-file -e "${PINNED_COMMIT}^{commit}" 2>/dev/null; then
  echo "Fetching llama.cpp ${PINNED_COMMIT} into ${SRC_DIR}..."
  git -C "$SRC_DIR" fetch --depth 1 origin "$PINNED_COMMIT"
fi

current_commit=$(git -C "$SRC_DIR" rev-parse --verify HEAD 2>/dev/null || true)
if [[ "$current_commit" != "$PINNED_COMMIT" ]]; then
  git -C "$SRC_DIR" checkout -q --detach "$PINNED_COMMIT"
fi

current_commit=$(git -C "$SRC_DIR" rev-parse --verify HEAD)
if [[ "$current_commit" != "$PINNED_COMMIT" ]]; then
  echo "error: expected llama.cpp commit $PINNED_COMMIT, got $current_commit" >&2
  exit 1
fi
echo "llama.cpp source: ${SRC_DIR} at ${current_commit}"

for patch_file in "$PATCH_FILE" "$BATCH_INVARIANT_PATCH_FILE"; do
  if git -C "$SRC_DIR" apply --check "$patch_file" >/dev/null 2>&1; then
    git -C "$SRC_DIR" apply "$patch_file"
    echo "Applied patch: $(basename -- "$patch_file")"
  elif git -C "$SRC_DIR" apply --reverse --check "$patch_file" >/dev/null 2>&1; then
    echo "Patch already applied: $(basename -- "$patch_file")"
  else
    echo "error: $patch_file does not apply cleanly to $SRC_DIR" >&2
    exit 1
  fi
done

cmake -S "$SRC_DIR" -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF

cmake --build "$BUILD_DIR" --target llama-server --parallel "$LLAMA_BUILD_JOBS"

BIN="$BUILD_DIR/bin/llama-server"
if [[ ! -x "$BIN" ]]; then
  echo "error: build completed but $BIN was not produced" >&2
  exit 1
fi

help_output=$("$BIN" --help 2>&1 || true)
for flag in --spec-draft-adaptive --spec-draft-p-min --spec-draft-n-min --batch-invariant; do
  if ! grep -Fq -- "$flag" <<<"$help_output"; then
    echo "error: built llama-server does not advertise $flag" >&2
    exit 1
  fi
done

echo "Built patched llama-server with DFlash2 adaptive drafting and batch invariance:"
echo "$BIN"
