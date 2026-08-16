#!/usr/bin/env python3
"""Validate canonical timing samples and emit the lean summary CSV."""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass


SAMPLE_FIELDS = [
    "run_id",
    "round",
    "variant",
    "scope",
    "M",
    "N",
    "K",
    "seed",
    "rep",
    "elapsed_ms",
]
SUMMARY_FIELDS = [
    "variant",
    "scope",
    "M",
    "N",
    "K",
    "count",
    "median_ms",
    "p90_ms",
    "gflops",
]
VARIANT_SCOPE = {
    "cpu": "compute_only",
    "cuda-cols": "kernel_only",
    "cuda-rows": "kernel_only",
    "cublas": "kernel_only",
}
VARIANT_ORDER = {name: index for index, name in enumerate(VARIANT_SCOPE)}


class ValidationError(ValueError):
    pass


@dataclass(frozen=True)
class Sample:
    run_id: str
    round: int
    variant: str
    scope: str
    m: int
    n: int
    k: int
    seed: int
    rep: int
    elapsed_ms: float


@dataclass(frozen=True)
class Summary:
    variant: str
    scope: str
    m: int
    n: int
    k: int
    count: int
    median_ms: float
    p90_ms: float
    gflops: float


def positive_int(value: str, field: str, line: int) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValidationError(f"line {line}: {field} must be an integer") from exc
    if parsed <= 0:
        raise ValidationError(f"line {line}: {field} must be positive")
    return parsed


def nonnegative_int(value: str, field: str, line: int) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValidationError(f"line {line}: {field} must be an integer") from exc
    if parsed < 0:
        raise ValidationError(f"line {line}: {field} must be non-negative")
    return parsed


def read_samples(path: Path) -> list[Sample]:
    if not path.is_file():
        raise ValidationError(f"sample file does not exist: {path}")

    samples: list[Sample] = []
    seen: set[tuple[object, ...]] = set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != SAMPLE_FIELDS:
            actual = ",".join(reader.fieldnames or [])
            raise ValidationError(
                f"unexpected sample schema: {actual!r}; expected {','.join(SAMPLE_FIELDS)!r}"
            )

        for line, row in enumerate(reader, start=2):
            if None in row or any(row[field] is None for field in SAMPLE_FIELDS):
                raise ValidationError(f"line {line}: wrong number of CSV fields")
            if any(row[field] == "" for field in SAMPLE_FIELDS):
                raise ValidationError(f"line {line}: fields must not be empty")

            run_id = row["run_id"]
            variant = row["variant"]
            if variant not in VARIANT_SCOPE:
                raise ValidationError(f"line {line}: unknown variant {variant!r}")
            scope = row["scope"]
            if scope != VARIANT_SCOPE[variant]:
                raise ValidationError(
                    f"line {line}: variant {variant!r} requires scope {VARIANT_SCOPE[variant]!r}"
                )

            round_number = positive_int(row["round"], "round", line)
            m = positive_int(row["M"], "M", line)
            n = positive_int(row["N"], "N", line)
            k = positive_int(row["K"], "K", line)
            seed = nonnegative_int(row["seed"], "seed", line)
            rep = positive_int(row["rep"], "rep", line)
            try:
                elapsed_ms = float(row["elapsed_ms"])
            except ValueError as exc:
                raise ValidationError(f"line {line}: elapsed_ms must be numeric") from exc
            if not math.isfinite(elapsed_ms) or elapsed_ms <= 0.0:
                raise ValidationError(f"line {line}: elapsed_ms must be finite and positive")

            identity = (run_id, round_number, variant, scope, m, n, k, seed, rep)
            if identity in seen:
                raise ValidationError(f"line {line}: duplicate timing sample identity")
            seen.add(identity)
            samples.append(
                Sample(
                    run_id,
                    round_number,
                    variant,
                    scope,
                    m,
                    n,
                    k,
                    seed,
                    rep,
                    elapsed_ms,
                )
            )

    if not samples:
        raise ValidationError("sample file contains no data rows")
    if len({sample.run_id for sample in samples}) != 1:
        raise ValidationError("sample file must contain exactly one run_id")
    if len({sample.seed for sample in samples}) != 1:
        raise ValidationError("sample file must contain exactly one seed")
    return samples


def nearest_rank(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return ordered[rank - 1]


def summarize(samples: list[Sample]) -> list[Summary]:
    grouped: dict[tuple[object, ...], list[float]] = defaultdict(list)
    for sample in samples:
        key = (
            sample.variant,
            sample.scope,
            sample.m,
            sample.n,
            sample.k,
        )
        grouped[key].append(sample.elapsed_ms)

    summaries: list[Summary] = []
    for key, elapsed in grouped.items():
        variant, scope, m, n, k = key
        median_ms = statistics.median(elapsed)
        p90_ms = nearest_rank(elapsed, 0.90)
        gflops = (2.0 * m * n * k) / (median_ms * 1_000_000.0)
        summaries.append(
            Summary(
                str(variant),
                str(scope),
                int(m),
                int(n),
                int(k),
                len(elapsed),
                median_ms,
                p90_ms,
                gflops,
            )
        )

    summaries.sort(
        key=lambda row: (
            row.m,
            row.n,
            row.k,
            VARIANT_ORDER[row.variant],
        )
    )
    return summaries


def format_number(value: float) -> str:
    return f"{value:.9g}"


def write_summary(path: Path, summaries: list[Summary]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS, lineterminator="\n")
            writer.writeheader()
            for row in summaries:
                writer.writerow(
                    {
                        "variant": row.variant,
                        "scope": row.scope,
                        "M": row.m,
                        "N": row.n,
                        "K": row.k,
                        "count": row.count,
                        "median_ms": format_number(row.median_ms),
                        "p90_ms": format_number(row.p90_ms),
                        "gflops": format_number(row.gflops),
                    }
                )
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate canonical timing samples and generate summary.csv."
    )
    parser.add_argument("samples", type=Path, help="canonical samples.csv")
    parser.add_argument("--output", required=True, type=Path, help="summary CSV path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.samples.resolve() == args.output.resolve():
        raise ValidationError("input and output paths must differ")
    summaries = summarize(read_samples(args.samples))
    write_summary(args.output, summaries)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValidationError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)
