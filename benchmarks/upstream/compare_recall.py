"""Compare complete rank-zero logs from accept_nano.py --long (TCP first)."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

# Pinned input IDs from the 512-token warmup and four original NemoSplit trials.
PROMPTS = {
    512: "6413b43fc81f5cb7ac7d53ca47bd1ba5f9ee792fba6a8460826c5ce76fd81b45",
    8192: "76f2822c43c7fc8627f4d1bc3e4d0c197c4ed0e4199fc59cdf8e321bfaa0f77c",
    16384: "f4092bcf197b82a98af180586142d70ee61f786a233e731204000a0269acc300",
    32768: "f3855f0dc07bc39c644e1fc4e0f32e4958ece163e3c84a214f39e468083bb887",
    65536: "f07fe03f7b8444f22c828c9af40997e5f941232eb77b7bc5bc154727db8cb115",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON key")
    return result


def expect(row, **fields):
    for key, value in fields.items():
        require(type(row.get(key)) is type(value) and row[key] == value, f"expected {key}={value}")


def validate(row, backend, n):
    expect(row, backend=backend, rank=0, n=n, input_sha256=PROMPTS[n],
           swapouts=0, peer_swapouts=0, pressure=1, peer_pressure=1, peer_offset_ok=1)
    count = row["tokens"]
    require(type(count) is int and 2 <= count <= 96, "invalid token count")
    require(type(row["eos"]) is bool and (row["eos"] or count == 96), "early stop without EOS")
    offsets = row["offsets"]
    require(isinstance(offsets, list) and offsets and
            all(type(v) is int and v == n + count - 1 for v in offsets), "wrong KV offsets")
    require(isinstance(row["answer"], str), "missing answer")
    expect(row, correct=row["answer"].lower() == "violet compass")
    require(isinstance(row["output_sha256"], str) and re.fullmatch("[0-9a-f]{64}", row["output_sha256"]),
            "invalid output hash")
    for key in ("ttft_s", "decode_tps"):
        x = row[key]
        require(type(x) in (int, float) and math.isfinite(x) and x > 0, f"bad {key}")
    for key in ("peak_B", "peer_peak_B", "process_read_B", "peer_read_B"):
        require(type(row[key]) is int and (1 if "peak" in key else 0) <= row[key] < 2**64, f"bad {key}")


def read(path, backend):
    rows, versions = [], None
    probe = loaded = done = False
    lengths = tuple(PROMPTS)
    with Path(path).open(encoding="utf-8-sig") as source:
        for line_no, raw in enumerate(source, 1):
            line = raw.strip()
            try:
                if line.startswith("DONE "):
                    require(not done and len(rows) == 5 and line == f"DONE {backend} rank 0 all five lengths",
                            "unexpected completion marker")
                    done = True
                if not line.startswith("{"):
                    continue
                row = json.loads(line, object_pairs_hook=unique)
                require(not row.get("stop"), "watchdog stopped the run")
                if "omlx" in row:
                    require(versions is None, "multiple runs")
                    expect(row, rank=0)
                    versions = tuple(row[k] for k in ("omlx", "mlx", "lm", "vlm"))
                    require(all(isinstance(v, str) and v for v in versions), "missing version")
                elif "strict" in row:
                    require(versions and not probe, "unexpected transport probe")
                    expect(row, rank=0, backend=backend, strict=True, gathered=[0, 1], bf16=True)
                    probe = True
                elif "cache_entries" in row:
                    require(probe and not loaded, "unexpected model load")
                    expect(row, rank=0, cache_entries=20, weights=27_496_588_740)
                    loaded = True
                elif "n" in row:
                    require(loaded and len(rows) < 5, "unexpected trial")
                    validate(row, backend, lengths[len(rows)])
                    rows.append(row)
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    require(done, f"{path}: incomplete {backend} run ({len(rows)}/5 trials, need DONE)")
    return versions, rows[1:]


def compare(ring, jaccl):
    versions, tcp = read(ring, "ring")
    other, rdma = read(jaccl, "jaccl")
    require(versions == other, "oMLX or MLX versions differ across runs")
    results = []
    for a, b in zip(tcp, rdma):
        match = a["output_sha256"] == b["output_sha256"]
        require(not match or a["tokens"] == b["tokens"], "same output hash with differing token counts")
        row = dict(input_tokens=a["n"], input_sha256=a["input_sha256"], output_hash_match=match)
        for prefix, trial in (("tcp", a), ("rdma", b)):
            row[prefix + "_prompt_tps"] = trial["n"] / trial["ttft_s"]
            for key in ("ttft_s", "decode_tps", "tokens", "eos", "correct", "output_sha256",
                        "peak_B", "peer_peak_B", "process_read_B", "peer_read_B", "swapouts",
                        "peer_swapouts", "pressure", "peer_pressure"):
                row[f"{prefix}_{key}"] = trial[key]
        matched = match and a["correct"] and b["correct"]
        row["ttft_change_pct"] = 100 * (b["ttft_s"] / a["ttft_s"] - 1) if matched else None
        row["decode_change_pct"] = 100 * (b["decode_tps"] / a["decode_tps"] - 1) if matched else None
        results.append(row)
    return results


def scores(row, mode):
    return (f"{row[mode + '_ttft_s']:8.3f} {row[mode + '_decode_tps']:7.2f}"
            f"  {row[mode + '_tokens']:3}")


def table(rows):
    print("oMLX | NemoChonk 95B oQ4e | 2 Macs, 20/20 | 1 trial per input and backend")
    print("              TCP ring              JACCL RDMA         Output   Recall")
    print("Input   TTFT s   tok/s  out     TTFT s   tok/s  out     hash    TCP/RDMA")
    for row in rows:
        recall = "/".join("yes" if row[m + "_correct"] else "no" for m in ("tcp", "rdma"))
        match = "yes" if row["output_hash_match"] else "no"
        print(f"{row['input_tokens']:5} {scores(row, 'tcp')}   {scores(row, 'rdma')}     {match:3}     {recall}")
    for m in ("tcp", "rdma"):
        a, b = (max(r[f"{m}_{k}"] for r in rows) / 1e9 for k in ("peak_B", "peer_peak_B"))
        reads = sum(r[m + "_process_read_B"] + r[m + "_peer_read_B"] for r in rows)
        print(f"{m.upper():4}  Peak MLX GB (0/1) {a:.3f}/{b:.3f}  Process reads {reads:,} B")
    print("0 new swapouts on both ranks | KV offsets checked | 512 warmup excluded")
    print("TTFT includes prefill. Decode excludes first token. Hash compares outputs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ring", type=Path)
    parser.add_argument("jaccl", type=Path)
    parser.add_argument("--csv", action="store_true", help="Write CSV to stdout instead of the table")
    args = parser.parse_args()
    try:
        data = compare(args.ring, args.jaccl)
        if args.csv:
            writer = csv.DictWriter(sys.stdout, fieldnames=data[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        else:
            table(data)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
