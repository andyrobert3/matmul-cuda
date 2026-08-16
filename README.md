# matmul-cuda

A deliberately small CUDA benchmark for explaining how thread-to-output mapping
changes matrix-multiplication performance. It compares four FP32 implementations of
row-major `A[M,K] * B[K,N] = C[M,N]`:

1. `cpu`: a textbook, single-threaded `i-j-k` triple loop.
2. `cuda-cols`: one output per thread, with `threadIdx.x` advancing across columns.
3. `cuda-rows`: one output per thread, with `threadIdx.x` advancing across rows.
4. `cublas`: strict/pedantic FP32 cuBLAS as a production-library reference.

The two CUDA kernels intentionally have no shared-memory or register tiling. Both use
fixed `32x8` blocks. `cuda-cols` gives neighboring x-lanes neighboring B loads and C
stores while broadcasting an A value; `cuda-rows` gives them strided A loads and C
stores while broadcasting a B value. This changes several access patterns at once, so
the names describe the mappings rather than claiming coalescing is the sole cause of a
timing difference.

This is an educational benchmark, not a GEMM library.

## Architecture

```text
src/benchmark.cu       CLI, experiment orchestration, canonical CSV output
src/kernels.cuh        CPU loop and the two visible naive CUDA kernels
src/cublas.cuh         strict FP32, row-major cuBLAS adapter
src/support.h          inputs, reference, validation, timing, and CUDA RAII
scripts/run.sh         correctness gate, immutable runs, and environment capture
scripts/summarize.py   median, p90, and GFLOP/s CSV reporting
scripts/profile_mapping.sh
                       isolated Nsight Compute comparison of the two mappings
results/               generated immutable run directories
```

The data path is intentionally direct:

```text
deterministic A/B -> CPU | cuda-cols | cuda-rows | cuBLAS -> raw samples.csv
                                                               |
                                                        summarize.py
                                                               |
                                                           summary.csv
```

## Requirements and build

- CUDA Toolkit 11 or newer, including cuBLAS.
- An NVIDIA GPU; the publication target is a full, non-MIG A100 80GB PCIe.
- CMake 3.18+, a C++17 host compiler, Python 3, and Git.

CUDA is required even for the CPU variant so that there is one build and one benchmark
contract. The default target is `sm_80`; override it for another development GPU.

```sh
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build -j
```

The benchmark is compiled with `-O3`; host code also uses `-march=native`.

## Correctness

Run the complete gate one variant at a time:

```sh
./build/matmul_bench check --variant cpu --output /tmp/cpu-correctness.csv
./build/matmul_bench check --variant cuda-cols --output /tmp/cuda-cols-correctness.csv
./build/matmul_bench check --variant cuda-rows --output /tmp/cuda-rows-correctness.csv
./build/matmul_bench check --variant cublas --output /tmp/cublas-correctness.csv
```

Each check includes a tiny, hand-verifiable `4x4x4` case, a `7x3x11` case smaller than
one warp in every dimension, and a non-aligned random `257x131x65` case. The validation
layer also self-checks that an injected NaN is rejected. Results are compared with a
double-accumulating reference using, per element:

```text
abs(observed - reference) <= 1e-3 + 1e-2 * abs(reference)
```

Observed and reference values must also be finite. A failed check prevents the run
script from recording benchmark timings.

That reference is a host `double` triple loop, so it is only affordable at small shapes.
`check-scale` covers the shapes actually benchmarked by comparing the GPU variants
against each other instead:

```sh
./build/matmul_bench check-scale --m 4096 --n 4096 --k 4096 --output /tmp/scale.csv
```

It appends two rows. `scale_exact_vs_cols` requires `cuda-rows` to match `cuda-cols`
**bitwise**: both kernels walk `k` in the same order over the same values and the build
sets no fast-math, so any difference at all is a defect rather than rounding.
`scale_vs_cublas` holds `cuda-cols` to the tolerance above, since cuBLAS accumulates in a
different order and is only expected to agree approximately. `scripts/run.sh` runs this
at the largest shape the selected mode will time, and gates timing on it like the rest.

Correctness records use one stable schema:

```text
variant,case,M,N,K,seed,max_abs_error,max_rel_error,passed,checksum
```

The checksum makes each computed output observable and provides a simple stability
signal; correctness is determined by the elementwise finite/tolerance checks, not by
checksum equality between implementations.

## One benchmark invocation

```sh
./build/matmul_bench run \
  --variant cuda-cols \
  --m 2048 --n 2048 --k 2048 \
  --warmup 10 --repetitions 50 \
  --seed 42 --run-id manual-example --round 1 \
  --output /tmp/samples.csv
```

The CLI accepts exactly `cpu`, `cuda-cols`, `cuda-rows`, and `cublas`. Matrix
dimensions and repetition counts must be positive; warmups may be zero.

## Reproducible suites

Build first, then run:

```sh
scripts/run.sh quick
scripts/run.sh full --confirm
```

`quick` is the development smoke suite and may run from a dirty working tree. It runs
one round of `256^3` for every variant plus `256x256x8` for the GPU variants, with one
warmup/three samples for CPU and three warmups/ten samples for CUDA and cuBLAS. `full`
is the publication suite: it requires an explicit confirmation, a clean Git working
tree, and a real commit. It runs two rounds and reverses variant order in round two to
reduce ordering bias.

The full suite uses two shape families:

- **Square ladder**, all variants: `256^3`, `512^3`, `1024^3`, `2048^3`. This is the
  size trend. The CPU stops here because a naive triple loop at `4096^3` takes longer
  than the whole rest of the suite.
- **K sweep**, GPU variants only: `M=N=4096` with `K` doubling from 1 to 4096. The
  strided mapping needs 4, 8, 16 then 32 sectors per warp load as `K` doubles, and
  saturates once `K` reaches 8. Every square shape sits past that point, so the sweep is
  what separates the ramp from the plateau. Its last point is a full `4096^3`.
- CPU: one warmup and five measured repetitions.
- CUDA/cuBLAS: ten warmups and 50 measured repetitions.

That is 110 benchmark invocations and 5,140 timing samples for a full run.

Each invocation creates a new UTC-named directory and refuses to reuse it:

```text
results/<UTC-run-id>/
  environment.txt
  correctness.csv
  samples.csv
  summary.csv
```

`environment.txt` captures the invocation, source revision and dirty state, CPU and
affinity, compilers, CUDA, and `nvidia-smi` once. It is not rewritten by individual
benchmark variants.

The runner invokes the summarizer automatically. To regenerate one explicitly:

```sh
python3 scripts/summarize.py \
  results/<run-id>/samples.csv \
  --output results/<run-id>/summary.csv
```

## Measurement contract

Only steady-state compute is measured:

- `cpu` uses a monotonic host clock around the triple loop. A compiler memory barrier
  and an untimed output checksum keep the work observable.
- `cuda-cols` and `cuda-rows` use CUDA events around one kernel launch. A and B are
  already device-resident and C is already allocated.
- `cublas` uses CUDA events around the GEMM call. Its handle, stream, and pedantic FP32
  compute mode are configured before timing.
- Warmups are never written as measured samples. Inputs and allocations, correctness,
  transfers, synchronization needed to read timing, checksums, and CSV I/O are outside
  the measured interval.

Inputs are deterministically generated from the recorded seed. Repetitions reuse the
same buffers, so reported GPU results are warm-cache, steady-state measurements—not
first-call or application end-to-end latency.

Every measured repetition is one canonical row; `rep` is one-based within each
benchmark invocation:

```text
run_id,round,variant,scope,M,N,K,seed,rep,elapsed_ms
```

`scope` is `compute_only` for CPU and `kernel_only` for CUDA/cuBLAS. The summary combines
rounds by variant, scope, and shape and reports count, median latency, nearest-rank p90,
and effective GFLOP/s derived from the median:

```text
variant,scope,M,N,K,count,median_ms,p90_ms,gflops
```

```text
GFLOP/s = (2 * M * N * K) / median_seconds / 1e9
```

This is the conventional GEMM operation count, not hardware-counted FLOPs.

## Mapping profiler

When Nsight Compute is available, profile one isolated `2048^3` launch from each naive
CUDA mapping:

```sh
scripts/profile_mapping.sh results/<run-id>
```

Profiler output is written below that run's `profile/` directory and never appended to
`samples.csv`. Source code tells us which addresses lanes request; cache/DRAM traffic
and bottlenecks require profiler evidence.

## No local NVIDIA GPU

First check the local machine:

```sh
command -v nvcc
nvidia-smi -L
cmake --version
python3 --version
```

If CUDA or a visible NVIDIA GPU is missing, an agent should follow [AGENTS.md](AGENTS.md)
and use a configured RunPod MCP. The MCP must support pod discovery/lifecycle, remote
shell execution, workspace upload or Git clone, and artifact download. RunPod and
registry credentials belong in the MCP or secret configuration—never in this repository,
commands captured in results, or uploaded source archives.

For an uploaded working-tree snapshot, compute the exact archive's SHA-256 and run
`quick` with `MATMUL_SOURCE_SNAPSHOT_SHA256=<64-hex-digest>` so the digest is captured
in `environment.txt`. A clean Git clone is identified by its recorded commit SHA.

Copyable agent request:

```text
Follow AGENTS.md. If no local NVIDIA GPU is available, use the configured
RunPod MCP, reuse a suitable A100 80GB PCIe pod, upload the current workspace,
run the quick correctness and benchmark suite, download the immutable result
directory, and stop only a pod you created.
```

For manual RunPod use, select a full A100 80GB PCIe with MIG disabled and a CUDA
development image such as `nvidia/cuda:12.4.1-devel-ubuntu22.04`. Ensure CMake, a host
C++ compiler, Python 3, and Git are available in the container. Do not install or alter
the host NVIDIA driver. Run the build commands above followed by `scripts/run.sh quick`;
run the full suite only with explicit approval for its time and cost.

## Interpretation and exclusions

- The CPU result is a textbook single-threaded baseline compiled with the documented
  flags, not optimized CPU BLAS and not guaranteed to use scalar instructions.
- The CUDA comparison is `x->columns` versus `x->rows`. It does not establish that
  coalescing alone caused the observed gap.
- CPU compute-only, CUDA kernel-only, and cuBLAS kernel-only scopes must remain clearly
  labeled; do not calculate speedups across mismatched scopes or machines.
- The cuBLAS result is strict/pedantic FP32, not a claim about maximum hardware or
  Tensor Core performance.
- There is deliberately no TF32, mixed precision, Tensor Core mode, transfer-inclusive
  timing, pinned/pageable comparison, NVTX, Nsight Systems, or CPU `perf` path.
- Repeated-buffer timing may be affected by caches. Do not infer DRAM transactions or a
  hardware bottleneck from source code or latency alone.
- Results are meaningful only with their raw samples, environment record, exact shape,
  seed, compiler flags, block dimensions, warmups/repetitions, and source revision.
