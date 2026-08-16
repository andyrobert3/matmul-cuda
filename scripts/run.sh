#!/usr/bin/env bash
# Run the correctness gate and a quick or publication benchmark sweep.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build}"
RESULTS_ROOT="${RESULTS_ROOT:-$REPO_ROOT/results}"
BENCH="${BENCH:-$BUILD_DIR/matmul_bench}"
SEED="${SEED:-42}"

usage() {
  cat <<'EOF'
Usage:
  scripts/run.sh quick
  scripts/run.sh full --confirm

quick runs one 256^3 shape with a reduced repetition count and permits a
dirty working tree. full runs the fixed publication sweep and requires both
--confirm and a clean Git commit.
EOF
}

die() {
  echo "error: $*" >&2
  exit 1
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

MODE=$1
shift
case "$MODE" in
  quick)
    [[ $# -eq 0 ]] || { usage >&2; exit 2; }
    ROUNDS=1
    CPU_WARMUP=1
    CPU_REPETITIONS=3
    GPU_WARMUP=3
    GPU_REPETITIONS=10
    ;;
  full)
    [[ $# -eq 1 && $1 == "--confirm" ]] || {
      echo "The full sweep is intentionally gated because it is long-running." >&2
      usage >&2
      exit 2
    }
    ROUNDS=2
    CPU_WARMUP=1
    CPU_REPETITIONS=5
    GPU_WARMUP=10
    GPU_REPETITIONS=50
    ;;
  -h|--help)
    usage
    exit 0
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac

if [[ "$MODE" == "full" ]]; then
  command -v git >/dev/null 2>&1 || die "full runs require Git."
  git -C "$REPO_ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1 || \
    die "full runs require a Git working tree."
  git -C "$REPO_ROOT" rev-parse --verify HEAD >/dev/null 2>&1 || \
    die "full runs require at least one Git commit."
  [[ -z "$(git -C "$REPO_ROOT" status --porcelain --untracked-files=normal)" ]] || \
    die "full runs require a clean working tree, including no untracked files."
fi

SNAPSHOT_SHA256="${MATMUL_SOURCE_SNAPSHOT_SHA256:-not-provided}"
if [[ "$SNAPSHOT_SHA256" != "not-provided" && \
      ! "$SNAPSHOT_SHA256" =~ ^[[:xdigit:]]{64}$ ]]; then
  die "MATMUL_SOURCE_SNAPSHOT_SHA256 must be a 64-character SHA-256 digest."
fi

command -v nvcc >/dev/null 2>&1 || die \
  "nvcc is unavailable. Follow AGENTS.md to run this benchmark through a configured RunPod MCP."
command -v nvidia-smi >/dev/null 2>&1 || die \
  "nvidia-smi is unavailable. Follow AGENTS.md to run this benchmark through a configured RunPod MCP."

if ! GPU_INVENTORY="$(nvidia-smi -L 2>&1)" || [[ -z "$GPU_INVENTORY" ]] || ! grep -q '^GPU ' <<<"$GPU_INVENTORY"; then
  die "no NVIDIA GPU is visible. Follow AGENTS.md to run this benchmark through a configured RunPod MCP."
fi

[[ -x "$BENCH" ]] || die \
  "$BENCH is not executable; configure and build the Release target first (see README.md)."
command -v python3 >/dev/null 2>&1 || die "python3 is required to summarize results."

mkdir -p "$RESULTS_ROOT"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_DIR="$RESULTS_ROOT/$RUN_ID"
[[ ! -e "$RUN_DIR" ]] || die "refusing to reuse immutable run directory: $RUN_DIR"
mkdir "$RUN_DIR"

ENVIRONMENT_FILE="$RUN_DIR/environment.txt"
CORRECTNESS_FILE="$RUN_DIR/correctness.csv"
SAMPLES_FILE="$RUN_DIR/samples.csv"
SUMMARY_FILE="$RUN_DIR/summary.csv"

on_exit() {
  local status=$?
  if [[ $status -ne 0 ]]; then
    echo "run failed; partial artifacts were retained in $RUN_DIR" >&2
  fi
}
trap on_exit EXIT

capture_environment() {
  {
    echo "[run]"
    printf 'timestamp_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf 'run_id=%s\n' "$RUN_ID"
    printf 'mode=%s\n' "$MODE"
    printf 'seed=%s\n' "$SEED"
    printf 'command='
    printf '%q ' "$0" "$MODE"
    [[ "$MODE" == "full" ]] && printf '%q ' "--confirm"
    printf '\n'
    printf 'source_snapshot_sha256=%s\n' "$SNAPSHOT_SHA256"
    echo

    echo "[git]"
    if command -v git >/dev/null 2>&1 && git -C "$REPO_ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
      printf 'commit=%s\n' "$(git -C "$REPO_ROOT" rev-parse --verify HEAD 2>/dev/null || echo no-commit)"
      if [[ -z "$(git -C "$REPO_ROOT" status --porcelain --untracked-files=normal)" ]]; then
        echo "dirty=false"
      else
        echo "dirty=true"
      fi
    else
      echo "commit=no-git-repository"
      echo "dirty=unknown"
    fi
    echo

    echo "[system]"
    uname -a 2>&1 || true
    if command -v lscpu >/dev/null 2>&1; then
      lscpu 2>&1 || true
    elif command -v sysctl >/dev/null 2>&1; then
      sysctl -n machdep.cpu.brand_string 2>&1 || true
    fi
    if command -v taskset >/dev/null 2>&1; then
      taskset -pc $$ 2>&1 || true
    elif [[ -r /proc/self/status ]]; then
      sed -n '/^Cpus_allowed_list:/p' /proc/self/status 2>&1 || true
    else
      echo "cpu_affinity=unavailable"
    fi
    echo

    echo "[toolchain]"
    cmake --version 2>&1 || true
    c++ --version 2>&1 || true
    nvcc --version 2>&1 || true
    python3 --version 2>&1 || true
    echo

    echo "[nvidia-smi -L]"
    printf '%s\n' "$GPU_INVENTORY"
    echo
    echo "[nvidia-smi]"
    nvidia-smi 2>&1 || true
  } >"$ENVIRONMENT_FILE"
}

capture_environment

echo "Run directory: $RUN_DIR"
echo "Running correctness gate..."
for variant in cpu cuda-cols cuda-rows cublas; do
  "$BENCH" check \
    --variant "$variant" \
    --seed "$SEED" \
    --output "$CORRECTNESS_FILE"
done

# The reference above is a host double loop, so it only runs at small shapes. This checks
# the largest shape the mode will actually time, comparing the GPU variants against each
# other instead of against the CPU.
if [[ "$MODE" == "quick" ]]; then
  SCALE_SHAPE=(256 256 256)
else
  SCALE_SHAPE=(4096 4096 4096)
fi
"$BENCH" check-scale \
  --m "${SCALE_SHAPE[0]}" --n "${SCALE_SHAPE[1]}" --k "${SCALE_SHAPE[2]}" \
  --seed "$SEED" \
  --output "$CORRECTNESS_FILE"

EXPECTED_CORRECTNESS_HEADER='variant,case,M,N,K,seed,max_abs_error,max_rel_error,passed,checksum'
[[ "$(head -n 1 "$CORRECTNESS_FILE")" == "$EXPECTED_CORRECTNESS_HEADER" ]] || \
  die "correctness output has an unexpected schema."
CORRECTNESS_ROWS=$(( $(wc -l <"$CORRECTNESS_FILE") - 1 ))
[[ $CORRECTNESS_ROWS -eq 14 ]] || \
  die "expected 14 correctness rows, found $CORRECTNESS_ROWS."

# Square ladder for the size trend, run by every variant. The CPU stops at 2048 because a
# naive triple loop at 4096 takes longer than the whole rest of the suite.
SQUARE_FULL_SHAPES=(256 512 1024 2048)
SQUARE_QUICK_SHAPES=(256)

# K sweep at a fixed output size, GPU variants only. The strided mapping needs 4, 8, 16
# then 32 sectors per warp load as K doubles, saturating once K reaches 8. Every square
# shape above already sits past that point, so this is the only way to observe the ramp
# instead of just the plateau. Its last point is a full 4096^3.
K_SWEEP_FULL_N=4096
K_SWEEP_FULL=(1 2 4 8 16 32 64 128 256 512 1024 2048 4096)
K_SWEEP_QUICK_N=256
K_SWEEP_QUICK=(8)

run_one() {
  local round=$1 variant=$2 m=$3 n=$4 k=$5
  local warmup repetitions
  if [[ "$variant" == "cpu" ]]; then
    warmup=$CPU_WARMUP
    repetitions=$CPU_REPETITIONS
  else
    warmup=$GPU_WARMUP
    repetitions=$GPU_REPETITIONS
  fi

  echo "round=$round variant=$variant shape=${m}x${n}x${k} warmup=$warmup repetitions=$repetitions"
  "$BENCH" run \
    --variant "$variant" \
    --m "$m" --n "$n" --k "$k" \
    --warmup "$warmup" \
    --repetitions "$repetitions" \
    --seed "$SEED" \
    --run-id "$RUN_ID" \
    --round "$round" \
    --output "$SAMPLES_FILE"
}

run_variant_shapes() {
  local round=$1 variant=$2
  local size k sweep_n
  local -a squares sweep

  if [[ "$MODE" == "quick" ]]; then
    squares=("${SQUARE_QUICK_SHAPES[@]}")
    sweep_n=$K_SWEEP_QUICK_N
    sweep=("${K_SWEEP_QUICK[@]}")
  else
    squares=("${SQUARE_FULL_SHAPES[@]}")
    sweep_n=$K_SWEEP_FULL_N
    sweep=("${K_SWEEP_FULL[@]}")
  fi

  for size in "${squares[@]}"; do
    run_one "$round" "$variant" "$size" "$size" "$size"
  done

  # The sweep exists to separate the two thread mappings, and the CPU baseline has no
  # warps to coalesce, so it stays on the square ladder only.
  if [[ "$variant" == "cpu" ]]; then
    return
  fi
  for k in "${sweep[@]}"; do
    run_one "$round" "$variant" "$sweep_n" "$sweep_n" "$k"
  done
}

echo "Correctness passed. Running benchmark sweep..."
ROUND_ONE_VARIANTS=(cpu cuda-cols cuda-rows cublas)
ROUND_TWO_VARIANTS=(cublas cuda-rows cuda-cols cpu)

for variant in "${ROUND_ONE_VARIANTS[@]}"; do
  run_variant_shapes 1 "$variant"
done

if [[ $ROUNDS -eq 2 ]]; then
  for variant in "${ROUND_TWO_VARIANTS[@]}"; do
    run_variant_shapes 2 "$variant"
  done
fi

EXPECTED_SAMPLES_HEADER='run_id,round,variant,scope,M,N,K,seed,rep,elapsed_ms'
[[ "$(head -n 1 "$SAMPLES_FILE")" == "$EXPECTED_SAMPLES_HEADER" ]] || \
  die "sample output has an unexpected schema."
SAMPLE_ROWS=$(( $(wc -l <"$SAMPLES_FILE") - 1 ))
# Derived from the shape lists so that adding or removing a shape cannot silently
# desync this assertion. Three GPU variants run the squares plus the sweep; the CPU
# runs the squares only.
if [[ "$MODE" == "quick" ]]; then
  SQUARE_COUNT=${#SQUARE_QUICK_SHAPES[@]}
  SWEEP_COUNT=${#K_SWEEP_QUICK[@]}
else
  SQUARE_COUNT=${#SQUARE_FULL_SHAPES[@]}
  SWEEP_COUNT=${#K_SWEEP_FULL[@]}
fi
EXPECTED_SAMPLE_ROWS=$(( ROUNDS * (SQUARE_COUNT * CPU_REPETITIONS +
                                   3 * (SQUARE_COUNT + SWEEP_COUNT) * GPU_REPETITIONS) ))
[[ $SAMPLE_ROWS -eq $EXPECTED_SAMPLE_ROWS ]] || \
  die "expected $EXPECTED_SAMPLE_ROWS timing samples, found $SAMPLE_ROWS."

echo "Summarizing $SAMPLE_ROWS raw samples..."
python3 "$REPO_ROOT/scripts/summarize.py" "$SAMPLES_FILE" --output "$SUMMARY_FILE"

trap - EXIT
echo "Complete: $RUN_DIR"
