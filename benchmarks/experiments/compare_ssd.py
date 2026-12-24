"""Validate a single ssd_bench.py stdout log and compare with the recorded 20/20 run.

    python compare_ssd.py ssd.log --baseline pair.json

The comparison includes differences in hardware count and runtime. It cannot
isolate SSD latency. Process reads include non-model reads. Expert fetches are
logical bytes and may be served by macOS's file cache.
"""
import argparse
import ast
import json
import math
from pathlib import Path
import re
from statistics import median

def reference():
    """Recompute the separate, original article baseline from its checked-in traces."""
    import sys
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "runner"))
    try:
        from compare import compare
    finally:
        sys.path.pop(0)
    data = root / "benchmarks/data"
    return compare(data/"session20-tcp.jsonl", data/"session20-rdma.jsonl")


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def unique(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), "Duplicate JSON key")
    return data


def comparison(log, baseline):
    lines = log.strip().splitlines()
    require(sum(line.startswith("oMLX 0.8.8 fraction 0.25 estimate ") for line in lines) == 1,
            "Expected one oMLX 0.8.8 run with 25% residency")
    layer_rows = [line for line in lines if line.startswith("Offloaded layers ")]
    require(len(layer_rows) == 1, "Missing or ambiguous slot materialization")
    layers = int(layer_rows[0].split()[2])
    require(layers == 28 and lines[-1].startswith("Complete "), "Incomplete offload run")
    totals = ast.literal_eval(lines[-1].removeprefix("Complete "))
    require(isinstance(totals, dict) and totals.get("layers") == layers, "Offload layer mismatch")
    rows = [json.loads(s, object_pairs_hook=unique) for s in lines if s.startswith("{")]
    require(len(rows) == 7, "Expected two warmups and five measured trials")
    counters = ("misses", "hits", "fetched_bytes")
    for i, row in enumerate(rows):
        require(isinstance(row, dict), "Expected JSON trial object")
        for key in ("trial", "n", "tokens", "peak_B", "process_read_B", *counters):
            require(type(row.get(key)) is int and row[key] >= (-1 if key == "trial" else 0),
                    f"Invalid {key} at row {i}")
        require(row["trial"] == i-1 and row["n"] == (29, 28, 42)[min(i, 2)],
                "Warmup or trial numbering or input length mismatch")
        require(1 <= row["tokens"] <= 128 and row["peak_B"] > 0, "Bad output or memory sample")
        require((row["misses"] > 0) == (row["fetched_bytes"] > 0), "Fetch/miss mismatch")
        for key in ("ttft_s", "decode_tps"):
            val = row.get(key)
            require(type(val) in (float, int) and math.isfinite(val) and val > 0, f"Invalid {key}")
        for key in ("input_sha256", "output_sha256"):
            require(isinstance(row.get(key), str) and re.fullmatch("[0-9a-f]{64}", row[key]),
                    f"Invalid {key}")
        if i >= 2:
            require(row["input_sha256"] == baseline["input_sha256"] and row["tokens"] == 128,
                    "Prompt or output length does not match the original garden benchmark")
    for key in counters:
        require(totals.get(key) == sum(row[key] for row in rows), f"{key} total mismatch")
    require(totals["fetched_bytes"] > 0, "No offload fetches observed")
    measured = rows[2:]
    output_matches = [r["output_sha256"] == p["output_sha256"]
                      for r, p in zip(measured, baseline["pairs"], strict=True)]
    timing = {f"median_{k}": median(r[k] for r in measured) for k in ("ttft_s", "decode_tps")}
    report = {
        "comparison": "One Mac oMLX vs historical two-Mac NemoSplit 20/20",
        "same_output_tokens_per_trial": output_matches,
        "ssd": {
            **timing,
            "logical_expert_fetch_B": sum(r["fetched_bytes"] for r in measured),
            "process_read_B": sum(r["process_read_B"] for r in measured),
            "peak_mlx_B": max(r["peak_B"] for r in measured),
            "offloaded_layers": layers,
        },
    }
    for mode in ("tcp", "rdma"):
        ref = baseline[mode]
        report[mode] = {k: ref[k] for k in timing}
    if not all(output_matches):
        report["warning"] = "Generated tokens differ. No matched speedup reported."
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("log", type=Path)
    cli.add_argument("--baseline", type=Path, help="New runner/compare.py --json summary. Default uses the original session20 records.")
    args = cli.parse_args()
    try:
        data = comparison(args.log.read_text(encoding="utf-8-sig"),
                          json.loads(args.baseline.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
                          if args.baseline else reference())
        print(json.dumps(data, indent=2, allow_nan=False))
    except (KeyError, IndexError, ValueError, OSError, SyntaxError, TypeError, OverflowError) as exc:
        cli.error(str(exc))
