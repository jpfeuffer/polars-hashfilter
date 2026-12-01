"""Fresh-process bytes-per-key benchmark for the uniqueness sets.

Each run inserts ``rows`` distinct synthetic keys (``key-<i>``, 5-13 bytes) in
chunks and reports the resident-memory growth per key. ``peak`` includes
transient rehash copies (only with ``--no-reserve``) and chunk buffers;
``steady`` is the resident size after all inserts.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time


SETS = ("StringHashSet", "BinaryHashSet", "Hash128Set")
KEYS = ("string", "int_string")
CHUNK = 1_000_000


def peak_bytes() -> int:
    scale = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale


def current_bytes() -> int:
    output = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(os.getpid())],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return int(output) * 1024


def worker(set_name: str, keys: str, rows: int, reserve: bool) -> None:
    import polars as pl
    import polars_hashfilter as hf

    set_type = getattr(hf, set_name)
    # Warm up the Polars/plugin code paths so they are not counted as set memory.
    warm = set_type()
    columns = ["k"] if keys == "string" else ["i", "k"]
    pl.DataFrame({"i": [0], "k": ["key-0"]}).select(
        hf.update(columns[0] if len(columns) == 1 else columns, warm)
    )
    del warm

    seen = set_type.with_capacity(rows) if reserve else set_type()
    baseline_peak = peak_bytes()
    baseline = current_bytes()
    target: str | list[str] = columns[0] if len(columns) == 1 else columns
    start = time.perf_counter()
    for offset in range(0, rows, CHUNK):
        chunk = pl.select(
            pl.int_range(offset, min(offset + CHUNK, rows), dtype=pl.Int64).alias("i")
        ).with_columns(k=pl.lit("key-") + pl.col("i").cast(pl.String))
        chunk.select(hf.update(target, seen))
        del chunk
    elapsed = time.perf_counter() - start
    assert len(seen) == rows
    steady = current_bytes() - baseline
    peak = peak_bytes() - baseline_peak
    record = {
        "set": set_name,
        "keys": keys,
        "rows": rows,
        "reserve": reserve,
        "seconds": round(elapsed, 2),
        "steady_bytes_per_key": round(steady / rows, 1),
        "peak_bytes_per_key": round(peak / rows, 1),
    }
    if hasattr(seen, "memory_usage"):
        record["memory_usage_bytes_per_key"] = round(seen.memory_usage() / rows, 1)
    print(json.dumps(record))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows", type=int, nargs="+", default=[10_000_000, 50_000_000, 100_000_000]
    )
    parser.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    parser.add_argument("--keys", nargs="+", choices=KEYS, default=list(KEYS))
    parser.add_argument("--no-reserve", action="store_true")
    parser.add_argument("--worker", choices=SETS)
    parser.add_argument("--key-kind", choices=KEYS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.key_kind, args.rows[0], not args.no_reserve)
        return
    for rows in args.rows:
        for keys in args.keys:
            for set_name in args.sets:
                if set_name == "StringHashSet" and keys != "string":
                    continue
                command = [
                    sys.executable,
                    __file__,
                    "--worker",
                    set_name,
                    "--key-kind",
                    keys,
                    "--rows",
                    str(rows),
                ]
                if args.no_reserve:
                    command.append("--no-reserve")
                result = subprocess.run(
                    command, check=True, capture_output=True, text=True
                )
                print(result.stdout.strip(), flush=True)


if __name__ == "__main__":
    main()
