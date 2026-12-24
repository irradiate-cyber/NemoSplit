"""Validate long20 logs and print one CSV row per measured length.

python3 compare_long.py results [--tag long20a] [--tcp-only]

Each file is TAG-{tcp,rdma}-rank{0,1}.jsonl. The 512-token warmup is
checked but never reported. Changes use 100 * (RDMA / TCP - 1).
TTFT includes prompt processing. Decode tok/s excludes the first token.
RDMA counters describe logical payloads. Memory peaks are per-process MLX
bytes divided by 1e9. A single run per length cannot establish variability.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

LENGTHS = (512, 8192, 16384, 32768, 65536)
RUNNER = "81db6a9bfd4bddf87cb7189a42c06f7dd2a5718feeb2108c60c40f1feb5d66bc"
PREVIOUS_RUNNER = "bd1ac165009acdb84b3ccd4e7190d20bd039e90a51f9b9ac82d7b7881b9d7df8"
ARCHIVED_RUNNER = "4941b83fa96a2df6f11dd0f05716462576bcd201652d43c3483569b3ee403bbd"
WEIGHTS = (26640944568, 26640950724)
COMMON = ("rank", "mode", "runner", "layout", "versions", "macos", "length",
          "cap", "window", "frames", "tx", "rx", "read", "pageins", "peak",
          "swapouts", "pressure")
LOCAL = ("ttft", "tps", "generated", "answer", "insha", "outsha")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_tag(tag):
    require(isinstance(tag, str) and re.fullmatch(r"[A-Za-z0-9]{1,48}", tag),
            "use a tag of 1 to 48 ASCII letters or digits")


def unique(items):
    data = {}
    for k, v in items:
        require(k not in data, f"duplicate key {k!r}")
        data[k] = v
    return data


def read(path, mode, rank):
    result = []
    with path.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f):
            try:
                require(i < len(LENGTHS), "extra record")
                r = json.loads(line, object_pairs_hook=unique)
                require(isinstance(r, dict) and set(r) == set(COMMON + (() if rank else LOCAL)),
                        "wrong fields for rank")
                require(r["runner"] in (RUNNER, PREVIOUS_RUNNER, ARCHIVED_RUNNER), "unknown runner fingerprint")
                require(not result or r["runner"] == result[0]["runner"], "mismatched runner")
                for k, v in dict(rank=rank, mode=mode, length=LENGTHS[i],
                                 cap=96, window=67584, pressure=1, swapouts=0).items():
                    require(type(r[k]) is type(v) and r[k] == v, f"expected {k}={v}")
                for k in ("frames", "tx", "rx", "read", "pageins", "peak"):
                    require(type(r[k]) is int and r[k] >= 0, f"invalid {k}")
                require(WEIGHTS[rank] <= r["peak"] <= 36*2**30, "invalid MLX peak")
                require(isinstance(r["macos"], str) and r["macos"].strip()
                        and isinstance(r["versions"], list) and len(r["versions"]) == 4
                        and all(isinstance(v, str) and v.strip() for v in r["versions"]),
                        "missing OS or runtime versions")
                for k in (("layout",) if rank else ("layout", "insha", "outsha")):
                    require(isinstance(r[k], str) and re.fullmatch("[a-f0-9]{64}", r[k]),
                            f"bad {k} digest")
                if not rank:
                    for k in ("ttft", "tps"):
                        require(type(r[k]) in (int, float) and math.isfinite(r[k]) and r[k] > 0,
                                f"invalid {k}")
                    require(type(r["generated"]) is int and 2 <= r["generated"] <= r["cap"],
                            "unexpected token count")
                    require(isinstance(r["answer"], str) and r["answer"].strip(), "missing answer")
                result.append(r)
            except (ValueError, OverflowError, RecursionError) as exc:
                raise ValueError(f"{path.name} line {i+1}: {exc}") from exc
    require(len(result) == len(LENGTHS), f"{path.name} needs five rows including warmup")
    return result


def collect(folder, tag="long20a", tcp_only=False):
    check_tag(tag)
    modes = ("tcp",) if tcp_only else ("tcp", "rdma")
    logs = {(m, i): read(Path(folder)/f"{tag}-{m}-rank{i}.jsonl", m, i)
            for m in modes for i in (0, 1)}
    ref = logs["tcp", 0][0]
    results = []
    for i, n in enumerate(LENGTHS):
        baseline = logs["tcp", 0][i]
        row = {"input_tokens": n, "generated_tokens": baseline["generated"]}
        for m in modes:
            a, b = logs[m, 0][i], logs[m, 1][i]
            for k in ("runner", "layout", "versions", "macos"):
                require(a[k] == b[k] == ref[k], f"{m} {n}: mismatched {k}")
            for k in ("insha", "outsha", "generated", "answer"):
                require(a[k] == baseline[k], f"{m} {n}: mismatched {k}")
            require(a["tx"] == b["rx"] and a["rx"] == b["tx"], f"{m} {n}: TX/RX mismatch")
            expected = (n // 128 + a["generated"] - 1) if m == "rdma" else 0
            require(a["frames"] == b["frames"] == expected, f"{m} {n}: expected {expected} frames")
            if m == "rdma":
                # Seven int32s per header and one finish header. Three int32s per reply.
                # Activations are [1, tokens, 3, 3072], with optional int32 attention indices.
                tokens = n + a["generated"] - 1
                body = a["tx"] - 28*(expected+1)
                require(a["rx"] == 12*expected and body % 4 == 0
                        and tokens*3*3072*2 <= body <= tokens*(3*3072+8192)*4,
                        f"{m} {n}: invalid logical byte count")
            else:
                require(a["tx"] == a["rx"] == 0, f"{m} {n}: unexpected RDMA bytes")
            recall = bool(re.fullmatch(r"violet\s+compass[.!]?", a["answer"].strip(), re.I))
            row[m+"_recall"] = "pass" if recall else "fail"
            row[m+"_ttft_s"] = f"{a['ttft']:.6f}"
            row[m+"_prompt_tps"] = f"{n/a['ttft']:.4f}"
            row[m+"_decode_tps"] = f"{a['tps']:.4f}"
            for j, record in enumerate((a, b)):
                prefix = f"{m}_rank{j}_"
                row[prefix+"peak_GB"] = f"{record['peak']/1e9:.6f}"
                row[prefix+"read_B"] = record["read"]
                row[prefix+"pageins"] = record["pageins"]
            if m == "rdma":
                row["rdma_frames"] = expected
                row["rdma_tx_B"] = a["tx"]
                row["rdma_rx_B"] = a["rx"]
                for key, label in [("ttft","ttft"), ("tps","decode_tps")]:
                    delta = 100*(a[key]/baseline[key]-1)
                    require(math.isfinite(delta), f"{n}: invalid change")
                    row[label+"_change_pct"] = f"{delta:.4f}"
        if i:
            results.append(row)
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--tag", default="long20a")
    p.add_argument("--tcp-only", action="store_true")
    args = p.parse_args(argv)
    try:
        rows = collect(args.folder, args.tag, args.tcp_only)
    except (ValueError, OSError, OverflowError) as exc:
        p.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
