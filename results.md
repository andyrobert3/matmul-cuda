# Benchmark results

Measured numbers backing part 2 of the CUDA matmul article.

| | |
|---|---|
| Run | `results/20260816T153122Z/` |
| Mode | `full` (2 rounds, variant order reversed in round 2) |
| Commit | `29779a28980a4be75cb8519747e07876fcec9702`, `dirty=false` |
| GPU | NVIDIA A100 80GB PCIe, MIG **Disabled**, driver 580.159.03 |
| Toolchain | nvcc 12.8.93, `sm_80`, cmake 3.28.3, g++ 13.3.0, Release `-O3` |
| Seed | 42 |
| Volume | 110 invocations, 5,140 timing samples, 14 correctness rows |

Scopes are not comparable across variants: `cpu` is `compute_only` (host clock around the
triple loop), CUDA and cuBLAS are `kernel_only` (CUDA events around one launch). GFLOP/s is
the conventional `2*M*N*K / median_seconds`, not hardware-counted FLOPs.

## 1. Opening table — 2048³

| variant | scope | median ms | p90 ms | GFLOP/s | % of cuBLAS | n |
|---|---|---|---|---|---|---|
| `cpu` | compute_only | 54487.8577 | 55090.1330 | 0.3 | 0.002% | 10 |
| `cuda-cols` | kernel_only | 4.6437 | 4.7308 | 3699.6 | **21.1%** | 100 |
| `cuda-rows` | kernel_only | 58.9295 | 58.9483 | 291.5 | **1.7%** | 100 |
| `cublas` | kernel_only | 0.9782 | 0.9883 | 17563.2 | — | 100 |

`cuda-rows` is 12.69× slower than `cuda-cols` at this shape.

## 2. Square ladder — GFLOP/s vs size

| size | `cpu` | `cuda-cols` | `cuda-rows` | `cublas` |
|---|---|---|---|---|
| 256³ | 1.6 | 1869.1 | 220.1 | 1924.0 |
| 512³ | 1.1 | 3342.7 | 274.2 | 8313.8 |
| 1024³ | 0.3 | 4036.9 | 291.1 | 15959.3 |
| 2048³ | 0.3 | 3699.6 | 291.5 | 17563.2 |

Median ms for the same points:

| size | `cpu` | `cuda-cols` | `cuda-rows` | `cublas` |
|---|---|---|---|---|
| 256³ | 20.8620 | 0.0180 | 0.1524 | 0.0174 |
| 512³ | 246.2173 | 0.0803 | 0.9788 | 0.0323 |
| 1024³ | 6464.8932 | 0.5320 | 7.3767 | 0.1346 |
| 2048³ | 54487.8577 | 4.6437 | 58.9295 | 0.9782 |

Two things to note: `cuda-rows` is pinned at ~291 GFLOP/s from 1024³ onward, and
`cuda-cols` peaks at 1024³ (4036.9) then *drops* at 2048³ (3699.6).

## 3. K sweep — M=N=4096, GPU variants only

| K | cols ms | cols GFLOP/s | rows ms | rows GFLOP/s | **ratio** |
|---|---|---|---|---|---|
| 1 | 0.08706 | 385.4 | 0.56448 | 59.4 | **6.48×** |
| 2 | 0.10400 | 645.3 | 0.55194 | 121.6 | 5.31× |
| 4 | 0.10246 | 1309.9 | 0.57224 | 234.5 | 5.58× |
| 8 | 0.12314 | 2180.0 | 0.58085 | 462.1 | 4.72× |
| 16 | 0.16992 | 3159.6 | 1.16214 | 462.0 | 6.84× |
| 32 | 0.29834 | 3599.1 | 3.89226 | 275.9 | **13.05×** |
| 64 | 0.56042 | 3831.9 | 7.56712 | 283.8 | 13.50× |
| 128 | 1.10861 | 3874.2 | 14.92933 | 287.7 | 13.47× |
| 256 | 2.25997 | 3800.9 | 29.63354 | 289.9 | 13.11× |
| 512 | 4.53970 | 3784.4 | 59.04110 | 291.0 | 13.01× |
| 1024 | 9.03498 | 3803.0 | 117.79096 | 291.7 | 13.04× |
| 2048 | 23.16350 | 2966.7 | 235.72243 | 291.5 | 10.18× |
| 4096 | 53.64381 | 2562.1 | 473.09277 | 290.5 | 8.82× |

### This contradicts part 1's prediction

Part 1 predicted the ratio would ramp 1×, 2×, 4×, 8× as K goes 1→8 and then stay flat.
The measurement shows none of that:

- **At K=1 the ratio is already 6.48×, not 1×.**
- There is no monotonic ramp. K=1→8 is flat-to-*decreasing* (6.48, 5.31, 5.58, 4.72).
- The jump happens at **K=32** (4.72× → 13.05×), not K=8.
- The plateau is **~13×**, not 8×.
- The ratio then *decays* at large K: 10.18× at K=2048, 8.82× at K=4096.

**Hypothesis, not measured:** part 1 counted sectors on the **A load** but not the **C
store**. In `matmul_x_rows_kernel` the store is `c[row*n + col]` with `row` varying across
lanes — a 16 KB stride at N=4096, so 32 separate sectors per warp store, **independent of
K**. That is a fixed penalty present at K=1 and never amortized, which would explain why
the ratio starts at ~6.5× instead of 1×. The A-load ramp (4→8→16→32 sectors, saturating at
K=8) would then sit on top of it.

This needs profiler confirmation. Per the repo's own interpretation rules, transaction
counts must not be inferred from latency alone.

## 4. Correctness

All 14 rows `passed=true`. The load-bearing one:

```
cuda-rows scale_exact_vs_cols: PASS  max_abs_error=0  max_rel_error=0
```

`cuda-rows` and `cuda-cols` produced **bitwise-identical outputs** at zero tolerance for
the recorded 256³ quick check and 4096³ full check. They use the same source-level
accumulation order and inputs, and the build disables fast math. This rules out differing
output values as the explanation for the measured gap. It does not prove that memory is
the only cost: the mappings also change address calculations, and timings alone cannot
identify the dominant hardware mechanism.

The strict/pedantic cuBLAS comparison differed from `cuda-cols` by `1.14e-5` at 256³ but
reported `max_abs_error=0` at 4096³. The harness requests the default pedantic GEMM and
does not record cuBLAS's internal algorithm selection. The correctness contract remains
tolerance-based: the full-size bitwise match is an observation from this run, not evidence
that cuBLAS generally accumulates identically to the naive kernel.

## 5. Not measured — Nsight Compute

The profiler comparison did not run:

```
ERR_NVGPUCTRPERM - The user does not have permission to access
NVIDIA GPU Performance Counters on the target device 0

CapEff: 00000000a80425fb   → bit 21 (CAP_SYS_ADMIN) clear
```

The driver gates performance counters behind `CAP_SYS_ADMIN` in the container or the host
module param `NVreg_RestrictProfilingToAdminUsers=0`. Container root does not suffice.
A counter-free section set (`LaunchStats`/`Occupancy`) fails identically.

Unobtained, therefore: **sectors per request on global loads, L1 and L2 hit rates, DRAM
throughput, achieved occupancy.** Part 1's open question — whether the slowdown is a
transaction-count story or a bandwidth story — remains unresolved, and the K-sweep result
above makes that data more important than it was, not less. Obtaining it requires a host
that grants counter access, not a retry on the same pod.

## Provenance

Built and run on RunPod pod `matmul-bench` (`49bhovds654o9d`), EU-RO-1, created for this
run and stopped afterwards. Source transferred as a `git bundle` of commit `29779a2`,
cloned on the pod and verified clean before the sweep — `environment.txt` records
`commit=29779a2…`, `dirty=false`. The earlier quick gate used a tar snapshot with
`source_snapshot_sha256=518aab7ecdc3658e1f9b6ef7e676b1ce8f702260f2ec3b5f08c51e142cd93251`.

Verification performed on the downloaded artifacts: headers exact on all three CSVs; 14
correctness rows; 5,140 samples all finite and positive; `summary.csv` reproduces exactly
from `samples.csv` via a local `scripts/summarize.py` re-run.
