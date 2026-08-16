#!/usr/bin/env bash
# Profile exactly one 2048^3 kernel launch for each naïve CUDA mapping.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build}"
BENCH="${BENCH:-$BUILD_DIR/matmul_bench}"
SEED="${SEED:-42}"

usage() {
  echo "Usage: scripts/profile_mapping.sh results/<run-id>" >&2
}

die() {
  echo "error: $*" >&2
  exit 1
}

[[ $# -eq 1 ]] || { usage; exit 2; }
[[ $1 != "-h" && $1 != "--help" ]] || { usage; exit 0; }
[[ -d "$1" ]] || die "run directory does not exist: $1"

RUN_DIR="$(cd "$1" && pwd -P)"
RESULTS_ROOT="$(cd "$REPO_ROOT/results" && pwd -P)"
case "$RUN_DIR" in
  "$RESULTS_ROOT"/*) ;;
  *) die "run directory must be an existing child of $RESULTS_ROOT" ;;
esac

command -v ncu >/dev/null 2>&1 || die "Nsight Compute (ncu) is not available."
command -v nvidia-smi >/dev/null 2>&1 || die \
  "nvidia-smi is unavailable; see AGENTS.md for the remote GPU workflow."
if ! GPU_INVENTORY="$(nvidia-smi -L 2>&1)" || [[ -z "$GPU_INVENTORY" ]] || ! grep -q '^GPU ' <<<"$GPU_INVENTORY"; then
  die "no NVIDIA GPU is visible; see AGENTS.md for the remote GPU workflow."
fi
[[ -x "$BENCH" ]] || die "$BENCH is not executable; build the Release target first."

PROFILE_DIR="$RUN_DIR/profile"
[[ ! -e "$PROFILE_DIR" ]] || die \
  "refusing to overwrite existing profiler artifacts: $PROFILE_DIR"
mkdir "$PROFILE_DIR"

{
  printf 'timestamp_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'benchmark=%s\n' "$BENCH"
  printf 'shape=2048x2048x2048\n'
  printf 'seed=%s\n' "$SEED"
  printf '%s\n' "$GPU_INVENTORY"
  ncu --version 2>&1
} >"$PROFILE_DIR/environment.txt"

profile_one() {
  local variant=$1
  local export_base="$PROFILE_DIR/$variant"
  local isolated_samples="$PROFILE_DIR/$variant-samples.csv"
  local log="$PROFILE_DIR/$variant-ncu.txt"

  echo "Profiling one 2048^3 $variant launch..."
  ncu \
    --set full \
    --launch-count 1 \
    --target-processes all \
    --export "$export_base" \
    --force-overwrite \
    -- "$BENCH" run \
      --variant "$variant" \
      --m 2048 --n 2048 --k 2048 \
      --warmup 0 \
      --repetitions 1 \
      --seed "$SEED" \
      --run-id "$(basename "$RUN_DIR")-profile" \
      --round 1 \
      --output "$isolated_samples" \
    >"$log" 2>&1

  [[ -s "$export_base.ncu-rep" ]] || die "ncu did not create $export_base.ncu-rep"
  [[ $(wc -l <"$isolated_samples") -eq 2 ]] || \
    die "profiled invocation did not produce exactly one isolated timing row."
  ncu --import "$export_base.ncu-rep" --csv \
    >"$PROFILE_DIR/$variant-ncu.csv" 2>>"$log"
}

profile_one cuda-cols
profile_one cuda-rows

echo "Profiler artifacts: $PROFILE_DIR"
echo "Canonical samples.csv was not modified."
