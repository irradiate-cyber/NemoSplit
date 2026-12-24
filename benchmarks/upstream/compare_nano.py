"""Compare five garden trials per oMLX transport offline. SSD results are descriptive."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import median

HISTORY = Path(__file__).resolve().parents[1] / "experiments/ssd-trials.csv"
TRIALS = [1, 2, 3, 4, 5]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items), "Duplicate JSON key")
    return obj


def measured(path, mode):
    rows = []
    with Path(path).open(encoding="utf-8-sig") as source:
        for line in source:
            if not line.lstrip().startswith("{"):
                continue
            try:
                row = json.loads(line, object_pairs_hook=unique)
            except json.JSONDecodeError:
                if '"trial"' in line:
                    raise
                continue
            if "trial" not in row:
                continue
            require(type(row["trial"]) is int, f"{mode} invalid trial number")
            if row["trial"] >= 1:
                rows.append(row)
    return rows


def historical():
    with HISTORY.open(encoding="utf-8-sig", newline="") as source:
        return [dict(trial=int(r["trial"]), n=int(r["input_tokens"]), tokens=int(r["output_tokens"]),
                     ttft_s=float(r["ttft_s"]), decode_tps=float(r["decode_tps"]),
                     process_read_B=int(r["process_read_B"])) for r in csv.DictReader(source)]


def profile(rows, mode):
    pair = mode in ("ring", "jaccl")
    require([r["trial"] for r in rows] == TRIALS, f"{mode} needs exactly trials 1 through 5 in order")
    fixed = dict(n=42, tokens=128)
    if pair:
        fixed.update(rank=0, swapouts=0, peer_swapouts=0, pressure=1, peer_pressure=1)
    for row in rows:
        label = f"{mode} trial {row['trial']}"
        for key, expected in fixed.items():
            require(type(row.get(key)) is int and row[key] == expected, f"{label} expected {key}={expected}")
        for key in ("ttft_s", "decode_tps"):
            value = row.get(key)
            require(type(value) in (int, float) and math.isfinite(value) and value > 0, f"{label} invalid {key}")
        for key in (("process_read_B", "peer_read_B") if pair else ("process_read_B",)):
            require(type(row.get(key)) is int and row[key] >= 0, f"{label} invalid {key}")
        if mode == "historical_ssd":
            continue
        if pair:
            require(row.get("backend") == mode, f"{label} wrong backend")
        else:
            require("backend" not in row and "rank" not in row, f"{label} expected a single-Mac SSD log")
            for key in ("hits", "misses", "fetched_bytes"):
                require(type(row.get(key)) is int and row[key] >= 0, f"{label} invalid {key}")
            require(bool(row["misses"]) == bool(row["fetched_bytes"]), f"{label} fetch/miss mismatch")
        for key in (("peak_B", "peer_peak_B") if pair else ("peak_B",)):
            require(type(row.get(key)) is int and row[key] > 0, f"{label} invalid {key}")
        for key in ("input_sha256", "output_sha256"):
            require(isinstance(row.get(key), str) and re.fullmatch("[0-9a-f]{64}", row[key]),
                    f"{label} invalid {key}")
    summary = dict(trials=len(rows), median_ttft_s=median(r["ttft_s"] for r in rows),
                   median_decode_tps=median(r["decode_tps"] for r in rows),
                   total_process_read_B=sum(r["process_read_B"] + (r["peer_read_B"] if pair else 0) for r in rows))
    if mode == "ssd":
        require(sum(r["fetched_bytes"] for r in rows) > 0, "No SSD offload fetches observed")
    return summary


def compare(ring, jaccl, ssd_log=None):
    a, b = measured(ring, "ring"), measured(jaccl, "jaccl")
    tcp, rdma = profile(a, "ring"), profile(b, "jaccl")
    report = dict(ring=tcp, jaccl=rdma, historical_ssd=profile(historical(), "historical_ssd"),
                  note="SSD profiles use one Mac and are separate from the paired comparison. "
                       "Process reads sum all measured ranks and trials. Physical SSD traffic and writes are unknown.")
    if ssd_log is not None:
        ssd = measured(ssd_log, "ssd")
        report["ssd"] = profile(ssd, "ssd")
        require(all(x["input_sha256"] == y["input_sha256"] for x, y in zip(a, ssd, strict=True)),
                "SSD and ring prompt hashes differ")
        report["ssd"]["logical_expert_fetch_B"] = sum(row["fetched_bytes"] for row in ssd)
        report["ssd"]["distinct_outputs"] = len({r["output_sha256"] for r in ssd})
        report["ssd"]["matching_ring_outputs"] = sum(
            x["output_sha256"] == y["output_sha256"] for x, y in zip(a, ssd, strict=True)
        )
    mismatches = {key: [x["trial"] for x, y in zip(a, b, strict=True) if x[key] != y[key]]
                  for key in ("input_sha256", "output_sha256")}
    if any(mismatches.values()) or len({r["input_sha256"] for r in a}) != 1:
        report["warning"] = "Token digests differ or the input changed across trials. Compare profiles separately."
        report["mismatched_trials"] = mismatches
    else:
        ratio = rdma["median_decode_tps"] / tcp["median_decode_tps"]
        report["jaccl_vs_ring"] = dict(decode_speedup=ratio, decode_gain_pct=100 * (ratio - 1),
                                       ttft_reduction_pct=100 * (1 - rdma["median_ttft_s"] / tcp["median_ttft_s"]))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ring", type=Path, help="Controller log for the TCP ring")
    cli.add_argument("jaccl", type=Path, help="Controller log for JACCL RDMA")
    cli.add_argument("--ssd-log", type=Path, help="Optional output of experiments/ssd_bench.py")
    args = cli.parse_args()
    try:
        print(json.dumps(compare(args.ring, args.jaccl, args.ssd_log), indent=2, allow_nan=False))
    except (KeyError, OSError, ValueError, TypeError, OverflowError, csv.Error) as exc:
        cli.error(str(exc))
