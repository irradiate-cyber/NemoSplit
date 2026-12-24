"""Check and summarize the rounded historical CSVs. No model or Mac required."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
from statistics import median

HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(folder, name):
    with (folder / name).open(encoding="utf-8-sig", newline="") as f:
        records = csv.DictReader(f)
        require(len(records.fieldnames) == len(set(records.fieldnames)), "Duplicate columns")
        data = []
        for row in records:
            require(None not in row and None not in row.values(), "Missing or extra field")
            for key, v in row.items():
                if key.endswith("_s") or key.endswith("_tps"):
                    row[key] = float(v)
                    require(math.isfinite(row[key]) and row[key] > 0, f"Bad timing in {name}")
                elif key.endswith("_prefix"):
                    size = 10 if name == "prefill-trials.csv" else 16
                    require(len(v) == size and re.fullmatch("[0-9a-f]+", v), "Bad token digest prefix")
                elif key != "method":
                    row[key] = int(v)
                    require(row[key] >= 0, f"Negative value in {name}")
            data.append(row)
        return data


def summary(folder=HERE):
    garden = read(folder, "ssd-trials.csv")
    pair = read(folder, "paired-42242bf.csv")
    for rows in (garden, pair):
        require([r["trial"] for r in rows] == list(range(1, 6)), "Expected 5 measured garden trials")
    for r in garden:
        require((r["input_tokens"], r["output_tokens"]) == (42, 128), "Wrong garden length")
        require(r["expert_fetched_B"] > 0 and r["misses"] > 0, "Missing SSD fetches")
    report = {"garden": {}, "recall": {}}
    for mode, rows, prefix in (("ssd", garden, ""), ("tcp", pair, "tcp_"), ("rdma", pair, "rdma_")):
        report["garden"][mode] = {k: median(r[prefix+k] for r in rows) for k in ("ttft_s", "decode_tps")}
    report["garden"]["ssd"].update({k: sum(r[k] for r in garden) for k in ("process_read_B", "expert_fetched_B")})

    tcp = read(folder, "prefill-trials.csv")
    ssd = read(folder, "ssd-recall.csv")
    require([r["input_tokens"] for r in ssd] == [128, 2049, 8192], "Wrong SSD schedule")
    lengths = [512, 128, 128, 129, 129] + [2049]*6 + [8192]*4
    modes = dict(W="warmup", A="serial", B="pipeline")
    by_size = defaultdict(list)
    for i, (row, n, mode) in enumerate(zip(tcp, lengths, "WABBAABBAABABBA", strict=True)):
        require((row["trial"], row["input_tokens"], row["method"]) == (i, n, modes[mode]),
                "Wrong TCP trial order")
        require(0 < row["output_tokens"] <= 96, "Wrong TCP output count")
        if i:
            by_size[n].append(row)
    for n, rows in by_size.items():
        require(len({(r["output_token_sha256_prefix"], r["output_tokens"]) for r in rows}) == 1,
                "TCP output count or digest prefix differs")
        result = report["recall"][n] = {}
        for mode in ("serial", "pipeline"):
            trials = [r for r in rows if r["method"] == mode]
            result[mode] = {k: median(r[k] for r in trials) for k in ("ttft_s", "decode_tps")}
            result[mode]["trials"] = len(trials)
        result["wait_reduction_pct"] = 100 * (1-result["pipeline"]["ttft_s"]/result["serial"]["ttft_s"])
    for row in ssd:
        require(0 < row["output_tokens"] <= 96 and row["expert_fetched_B"] > 0, "Bad SSD recall data")
        report["recall"][row["input_tokens"]]["ssd"] = {
            k: row[k] for k in ("ttft_s", "decode_tps", "process_read_B", "expert_fetched_B")}
    return report


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2, allow_nan=False))
