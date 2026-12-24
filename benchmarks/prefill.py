"""Two-Mac TCP prefill comparison. Run on both ranks with the same checkout."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys

root = Path(__file__).resolve().parents[1]
installed = Path.home() / "Applications/NemoSplit"
sys.path[:0] = [str(root / "runner"), str(installed)]
import benchmark
import launch
import split

# One warmup, boundary checks, then balanced serial/pipeline measurements.
FULL = [(512, "W"), (128, "A"), (128, "B"), (129, "B"), (129, "A")]
FULL += [(2049, m) for m in "ABBAAB"] + [(8192, m) for m in "ABBA"]
QUICK = [(512, "W")] + [(n, m) for n in (129, 2049, 8192) for m in "AB"]


def trial(schedule):
    def compare(sock, stage, tok, args):
        split.match(sock, {"schedule": [list(t) for t in schedule]})
        hashes = {}
        timings = {}
        for i, (length, mode) in enumerate(schedule):
            stage.prefill = "pipeline" if mode == "B" else "serial"
            if args.rank == 0:
                ids = split.recall_ids(tok, length)
                split.require(len(ids) == length, "Wrong input size")
            stage.reset(split.reserve_for(length, args, False))
            split.check_ram()
            split.mx.reset_peak_memory()
            split.match(sock, {"trial": i})
            if args.rank:
                split.serve(sock, stage, args, length, False)
            else:
                out, answer, ttft, seconds = split.drive(sock, stage, tok, ids, args, length, False)
                pair = (benchmark.digest(ids), benchmark.digest(out))
                print(json.dumps(dict(trial=i, method=stage.prefill if i else "warmup",
                                      input_tokens=length, output_tokens=len(out),
                                      input_sha256=pair[0], output_sha256=pair[1],
                                      ttft_s=ttft, decode_tps=(len(out)-1)/max(seconds, 1e-6))))
                split.require("violet compass" in answer.lower(), "Recall failed")
                split.require(hashes.setdefault(length, pair) == pair, "Token mismatch")
                if i:
                    timings.setdefault(length, {"A": [], "B": []})[mode].append(ttft)
            split.check_ram(report=True)
        split.match(sock, {"completed": len(schedule)})
        for n, times in timings.items():
            a, b = median(times["A"]), median(times["B"])
            print(f"{n} TCP serial {a:.4f}s pipeline {b:.4f}s reduction {100*(1-b/a):.2f}%")
        print("PASS", len(schedule), "trials including warmup, rank", args.rank)
    return compare


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rank", choices=["0", "1"])
    p.add_argument("peer")
    p.add_argument("--quick", action="store_true", help="One trial per schedule and size")
    args = p.parse_args()
    os.environ.update(launch.session_env("tcp"))
    model = (installed / "model-dir.txt").read_text().strip()
    split.main(on_ready=trial(QUICK if args.quick else FULL),
               argv=[args.rank, launch.get_local(), args.peer, "--model", model,
                     "--transport", "tcp", "--run", "--context", "32768", "--tokens", "96"])
