#!/usr/bin/env bash
# Build the Inkling 2 Mini bench-worker, Metal library, and staged binary layout.
# On official/ranked runs, compiles through tools/sandboxed-build.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -d weights ]] || { echo 'build-inkling2-worker: staged weights are required' >&2; exit 1; }
mkdir -p .build-worker/clang-module-cache
swiftpm_sandbox_flags=()
if [[ "${RUNNER_ENVIRONMENT:-}" == "self-hosted" || "${MLXFAST_OFFICIAL_BENCHMARK_RUN:-0}" == "1" ]]; then
  if [[ "${MLXFAST_PRE_RESOLVED_PACKAGES:-0}" != "1" ]]; then
    swift package resolve --force-resolved-versions --scratch-path .build-worker
  fi
  swiftpm_sandbox_flags=(--disable-sandbox --skip-update --manifest-cache local)
fi
CLANG_MODULE_CACHE_PATH="${CLANG_MODULE_CACHE_PATH:-${PWD}/.build-worker/clang-module-cache}" \
  ./tools/sandboxed-build.sh --write "${PWD}/.build-worker" -- \
  swift build -c release --force-resolved-versions "${swiftpm_sandbox_flags[@]+"${swiftpm_sandbox_flags[@]}"}" \
  --scratch-path .build-worker --product bench-worker
./tools/build-mlx-metallib.sh
./tools/stage-bench-worker.sh
