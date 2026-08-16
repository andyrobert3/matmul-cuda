# Agent instructions

This repository requires CUDA and an NVIDIA GPU. Do not replace a missing GPU with a
CPU-only build or present unexecuted CUDA paths as validated.

## Local-first decision flow

Before building or benchmarking, run these non-destructive checks:

```sh
command -v nvcc
nvidia-smi -L
cmake --version
python3 --version
```

If `nvcc`, a visible NVIDIA GPU, CMake, and Python 3 are available, build and validate
locally. Otherwise, discover a configured RunPod MCP by capability. Tool names are
environment-specific; find capabilities to:

- List and inspect existing pods.
- Execute remote shell commands.
- Upload a workspace snapshot or clone a Git commit.
- Download result directories and logs.
- Create and stop pods under the lifecycle policy below.

If all of those capabilities are not available, stop and tell the user to configure a
RunPod MCP exposing lifecycle, remote execution, upload, and download. Never put a
RunPod API key in a repository file or command, and never silently substitute a
CPU-only result.

## Required remote target

- NVIDIA A100 80GB PCIe, using the full GPU with MIG disabled.
- A different GPU or MIG configuration requires explicit user approval and must be
  called out in the result interpretation.
- CUDA 11+ development image; prefer
  `nvidia/cuda:12.4.1-devel-ubuntu22.04`.
- CMake, a host C++ compiler, Python 3, and Git available in the container.
- Never install, replace, or modify the NVIDIA host driver from inside a pod.

Confirm the actual GPU, MIG state, and toolchain before trusting a run.

## Pod lifecycle and cost

- Reuse an existing suitable pod automatically when one is available.
- Ask the user before creating any paid pod.
- Never terminate or delete a pod.
- Stop a pod only when this agent created it for the current task, and only after all
  artifacts and failure logs have been downloaded and checked.
- Never stop a pre-existing user pod.
- Always obtain explicit user approval before a full sweep because it incurs additional
  runtime and cost. Approval to run `quick` is not approval to run `full`.

Track whether the current agent created the pod. When uncertain, treat it as
pre-existing and leave it running.

## Source transfer and provenance

For quick validation, the current dirty working tree may be uploaded as a snapshot.
Exclude at least:

```text
.git/
build/
results/
.env
.env.*
```

Also exclude credentials, SSH keys, cloud configuration, caches, and unrelated
workspace data. Compute a SHA-256 of the exact uploaded archive and ensure that digest
is recorded in the downloaded run's `environment.txt`.
Pass that digest to the runner as `MATMUL_SOURCE_SNAPSHOT_SHA256`; it is
provenance, not a credential. For example:

```sh
MATMUL_SOURCE_SNAPSHOT_SHA256=<64-hex-archive-digest> scripts/run.sh quick
```

Publication and full runs require a clean Git working tree and an actual commit. Use
that exact commit SHA: clone it remotely when repository access is available, or upload
a clean snapshot of that commit otherwise. Record both the commit and transfer method.
Never upload tokens or private keys to make a clone work; use the MCP's configured
secret facilities.

## Build and quick validation

Use these commands in the transferred repository:

```sh
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build -j
scripts/run.sh quick
```

For an uploaded snapshot, replace the final command with the digest-bearing form above.
A Git-cloned clean commit may use the plain command.

Do not proceed to a full run unless the build and every quick correctness check pass.
Run this only after explicit full-sweep approval:

```sh
scripts/run.sh full --confirm
```

Never install dependencies or make system changes on a reused pod without approval.
Do not change GPU model, enable MIG, or repeatedly create replacement pods to work
around a failure.

## Artifact retrieval

Download the complete new `results/<UTC-run-id>/` directory to local `results/`. Before
stopping an agent-created pod, verify that all four expected files are non-empty:

```text
environment.txt
correctness.csv
samples.csv
summary.csv
```

Parse both CSV files, confirm their headers, and check that `samples.csv` contains
finite positive timings. Preserve profiler artifacts under `profile/` when profiling
was requested. Do not merge a remote run into an existing result directory.

## Failure policy

If configuration, build, correctness, or the quick suite fails:

1. Do not start the full sweep.
2. Download the build/run logs, `nvidia-smi` output, CUDA/compiler versions, and any
   partial result files.
3. Report the failing command and evidence. Do not claim the affected path is validated.
4. Do not switch GPU models, recreate pods repeatedly, or modify a reused pod without
   explicit approval.
5. After evidence is safely downloaded, stop only a pod created for this task; leave
   every pre-existing pod untouched.

Secrets must never appear in source, logs, captured commands, environment records, or
downloaded benchmark artifacts.
