"""One 512-token warmup, then full retrieval on four prompt lengths."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys

import benchmark
import compare_long
import fabric

RESULTS = Path(__file__).resolve().parent / "results"


def preflight(rank, mode, tag):
    fabric.require(not sys.flags.optimize,
                   "Run the long benchmark without -O, -OO or PYTHONOPTIMIZE")
    fabric.require(rank in (0, 1) and mode in ("tcp", "rdma"), "Invalid rank or transport")
    compare_long.check_tag(tag)
    fabric.require(fabric.source_hash() == compare_long.RUNNER,
                   "Runner fingerprint differs from the current long benchmark pin")
    fabric.require(not RESULTS.is_symlink() and (not RESULTS.exists() or RESULTS.is_dir()),
                   "Expected a local results directory")
    dest = RESULTS / f"{tag}-{mode}-rank{rank}.jsonl"
    fabric.require(not dest.exists() and not dest.is_symlink(),
                   f"{dest} already exists. Choose a new tag on both Macs")
    return dest


def run(sock, stage, tok, args, tag, dest):
    import split
    lane = fabric.current(sock)
    fabric.require(args.runner == compare_long.RUNNER, "Runner changed during startup")
    fabric.require((lane is not None) == (args.transport == "rdma"), "Transport mismatch")
    version = platform.mac_ver()[0]
    split.match(sock, {"long20": tag, "macOS": version})
    RESULTS.mkdir(mode=0o700, exist_ok=True)
    with dest.open("x", encoding="utf-8") as log:
        for seq, length in enumerate(compare_long.LENGTHS):
            if not args.rank:
                ids = split.recall_ids(tok, length)
                fabric.require(len(ids) == length, "Unexpected retrieval prompt length")
            stage.reset(split.reserve_for(length, args, False))
            split.mx.reset_peak_memory()
            before = benchmark.sample(split, lane)
            split.match(sock, {"start": seq})
            start = split.io_totals()
            if not args.rank:
                output, answer, first, elapsed = split.drive(sock, stage, tok, ids, args, length, False)
            else:
                split.serve(sock, stage, args, length, False)
            end = split.io_totals()
            after = benchmark.sample(split, lane)
            row = dict(rank=args.rank, mode=args.transport, runner=args.runner, layout=args.digest,
                       versions=args.versions, macos=version, length=length, cap=args.tokens,
                       window=args.context, frames=after["frames"]-before["frames"],
                       tx=after["sent"]-before["sent"], rx=after["received"]-before["received"],
                       read=end[1]-start[1], pageins=end[0]-start[0], peak=after["peak"],
                       swapouts=after["swapouts"]-before["swapouts"], pressure=after["pressure"])
            if not args.rank:
                row.update(ttft=first, tps=(len(output)-1)/elapsed, generated=len(output),
                           answer=answer, insha=benchmark.digest(ids), outsha=benchmark.digest(output))
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print("RECORDED", length, "frames", row["frames"], "read", row["read"],
                  "swapouts", row["swapouts"], flush=True)
    split.match(sock, {"completed": tag})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rank", type=int, choices=(0, 1))
    p.add_argument("mode", choices=("tcp", "rdma"))
    p.add_argument("tag")
    p.add_argument("local")
    p.add_argument("peer")
    a = p.parse_args(argv)
    try:
        dest = preflight(a.rank, a.mode, a.tag)
    except ValueError as exc:
        p.error(str(exc))

    import split
    def ready(sock, stage, tok, args):
        run(sock, stage, tok, args, a.tag, dest)

    split.main(on_ready=ready, argv=[str(a.rank), a.local, a.peer, "--run", "--context", "67584",
               "--tokens", "96", "--transport", a.mode, "--prefill", "serial",
               "--recall", ",".join(map(str, compare_long.LENGTHS))])


if __name__ == "__main__":
    os.umask(0o077)
    main()
