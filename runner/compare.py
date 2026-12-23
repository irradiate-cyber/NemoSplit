"""Compare one completed, matched pair of NemoChonk garden benchmarks.

    python3 compare.py tcp.jsonl rdma.jsonl [--json]

The default is a Markdown report on stdout. Exit status 2 means that
validation failed. Only recorded controller measurements are compared.
No model, macOS framework, external library or network is needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import sys


MODEL = "mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp"
GARDEN = ("Write a detailed, numbered guide to caring for a vegetable garden, "
          "including 30 different practical tips. Give a paragraph for each tip.")
PROMPT = hashlib.sha256(GARDEN.encode("utf-8")).hexdigest()
TRIALS = range(1, 6)
COMMON = ("pair_id", "model", "layout", "versions", "runner_sha256", "prompt_sha256", "input_sha256", "macos", "python",
          "context", "cap", "input_tokens", "output_tokens")
HISTORICAL = {
    "source": "NemoSplit/measurements.csv, trials 3–7",
    "median_ttft_s": 0.210,
    "median_decode_tps": 17.04,
    "range_decode_tps": [16.63, 18.42],
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def unique_fields(pairs):
    values = {}
    for key, value in pairs:
        require(key not in values, f"duplicate field {key!r}")
        values[key] = value
    return values


def reject_constant(name):
    raise ValueError(f"invalid number {name}")


def validate(row, transport):
    require(isinstance(row, dict), "each line must be a JSON object")
    for key, expected in {
        "transport": transport, "backend": {"tcp": "tcp", "rdma": "jaccl"}[transport],
        "model": MODEL, "prompt_sha256": PROMPT, "input_tokens": 42, "output_tokens": 128,
        "context": 32768, "cap": 128, "pressure_ok": True, "swapouts_delta": 0,
    }.items():
        got = row.get(key)
        require(type(got) is type(expected) and got == expected, f"expected {key} = {expected!r}")

    trial = row.get("trial")
    require(type(trial) is int and trial in TRIALS, "expected integer trial 1 through 5")
    pair_id = row.get("pair_id")
    require(isinstance(pair_id, str) and pair_id.strip() and pair_id.isprintable(),
            "missing or invalid pair_id")
    versions = row.get("versions")
    require(isinstance(versions, list) and len(versions) == 4 and
            all(isinstance(v, str) and v.strip() and v.isprintable() for v in versions),
            "expected four runtime version strings")
    for key in ("macos","python"):
        require(isinstance(row.get(key), str) and bool(row[key].strip()), f"missing {key}")
    for key in ("layout", "runner_sha256", "input_sha256", "output_sha256"):
        digest = row.get(key)
        require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest),
                f"expected 64 lowercase hex characters for {key}")
    for key in ("ttft_s", "decode_tps"):
        number = row.get(key)
        require(type(number) in (int, float) and math.isfinite(number) and number > 0,
                f"expected positive, finite {key}")
    size = row.get("rdma_bytes")
    require(type(size) is int and (size == 0 if transport == "tcp" else size > 0),
            f"rdma_bytes inconsistent with {transport}")
    require(row.get("warmup", False) is False and row.get("ok", True) is True,
            "warmup or failed run in measured trials")


def load(path, transport):
    trials = {}
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                row = json.loads(line, object_pairs_hook=unique_fields, parse_constant=reject_constant)
                validate(row, transport)
                trial = row["trial"]
                require(trial not in trials, f"duplicate trial {trial}")
                trials[trial] = row
            except (ValueError, OverflowError, RecursionError) as exc:
                raise ValueError(f"{path}, line {line_no} – {exc}") from exc
    missing = sorted(set(TRIALS) - trials.keys())
    require(not missing, f"{path} is missing measured trials {missing}")
    return trials


def aggregate(rows):
    times = [row["ttft_s"] for row in rows.values()]
    rates = [row["decode_tps"] for row in rows.values()]
    return {
        "median_ttft_s": median(times),
        "range_ttft_s": [min(times), max(times)],
        "median_decode_tps": median(rates),
        "range_decode_tps": [min(rates), max(rates)],
        "rdma_bytes_total": sum(row["rdma_bytes"] for row in rows.values()),
    }


def compare(tcp_path, rdma_path):
    tcp, rdma = load(tcp_path, "tcp"), load(rdma_path, "rdma")
    info = {key: tcp[1][key] for key in COMMON}
    pairs = []
    for i in TRIALS:
        for row in (tcp[i], rdma[i]):
            for key in COMMON:
                require(row[key] == info[key], f"{row['transport']} trial {i} – mismatched {key}")
        require(tcp[i]["output_sha256"] == rdma[i]["output_sha256"],
                f"trial {i} – TCP and RDMA output token digests differ")
        pairs.append({"trial": i, "output_sha256": tcp[i]["output_sha256"],
                      "tcp_ttft_s": tcp[i]["ttft_s"], "tcp_decode_tps": tcp[i]["decode_tps"],
                      "rdma_ttft_s": rdma[i]["ttft_s"], "rdma_decode_tps": rdma[i]["decode_tps"]})
    a, b = aggregate(tcp), aggregate(rdma)
    deltas = {
        "decode_change_pct": (b["median_decode_tps"] / a["median_decode_tps"] - 1) * 100,
        "ttft_change_pct": (b["median_ttft_s"] / a["median_ttft_s"] - 1) * 100,
    }
    require(all(math.isfinite(v) for v in deltas.values()), "non-finite timing comparison")
    return {**info, "tcp": a, "rdma": b, "rdma_vs_tcp": deltas,
            "pairs": pairs, "historical_tcp": HISTORICAL}


def markdown(report):
    d = report["rdma_vs_tcp"]
    a, b = report["tcp"], report["rdma"]
    lines = [
        "# NemoChonk Nano 95B on two Macs",
        "",
        "Five matched garden trials per transport. Each ran 42 formatted input tokens "
        "and hit the 128-token output limit. Each pair has matching output token digests.",
        "",
        "| Trial | TCP first token, s | RDMA first token, s | TCP decode, tok/s | RDMA decode, tok/s |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for p in report["pairs"]:
        lines.append(f"| {p['trial']} | {p['tcp_ttft_s']:.3f} | {p['rdma_ttft_s']:.3f} | "
                     f"{p['tcp_decode_tps']:.2f} | {p['rdma_decode_tps']:.2f} |")
    lines += [
        f"| **Median** | {a['median_ttft_s']:.3f} | {b['median_ttft_s']:.3f} | "
        f"{a['median_decode_tps']:.2f} | {b['median_decode_tps']:.2f} |",
        "",
        f"Relative to the fresh TCP median, RDMA changed decode throughput by "
        f"**{d['decode_change_pct']:+.2f}%** and time to first generated token by "
        f"**{d['ttft_change_pct']:+.2f}%**. Higher throughput and lower time are better.",
        "",
        f"The RDMA runs reported {b['rdma_bytes_total']:,} logical RDMA bytes. Both sets of records "
        "report normal memory pressure and zero new swapouts. These measurements cover "
        "short requests. They do not establish sustained performance or long-context speed.",
        "",
        "The earlier TCP test recorded 17.04 decode tok/s and 0.210 s to first token "
        "at the median. Those historical trials are excluded from the percentage changes.",
    ]
    if len({p["output_sha256"] for p in report["pairs"]}) > 1:
        lines += ["", "**Run variation.** Generated token sequences varied between trial numbers, "
                  "although each same-numbered pair matched."]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tcp", help="TCP controller JSONL")
    parser.add_argument("rdma", help="JACCL controller JSONL")
    parser.add_argument("--json", action="store_true", help="emit machine-readable metrics")
    args = parser.parse_args(argv)
    try:
        result = compare(args.tcp, args.rdma)
        print(json.dumps(result, indent=2, allow_nan=False) if args.json else markdown(result))
    except (ValueError, OSError, OverflowError) as exc:
        print(f"Comparison rejected – {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
