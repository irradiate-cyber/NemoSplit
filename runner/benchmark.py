"""The original 42-token garden benchmark with measured, matched worker data."""
import hashlib
import json
import os
import platform
import struct
import sys
from pathlib import Path

import compare
import fabric
import wire

WARMUPS = (
    ("What is 17 times 23? Reply with just the integer.", "391"),
    ("What is the capital of Japan? Give only the city name.", "tokyo"),
)


def digest(ids):
    return hashlib.sha256(struct.pack(f">{len(ids)}I", *ids)).hexdigest()


def sample(m, lane):
    m.check_ram()
    _, swaps, _, pressure = m.memory()
    m.require(swaps == m.original_outs and pressure == 1, "Memory guard tripped at sample")
    return dict(swapouts=swaps, pressure=pressure, peak=int(m.mx.get_peak_memory()),
                sent=lane.sent if lane else 0, received=lane.received if lane else 0,
                frames=lane.frames if lane else 0)


def run(m, sock, stage, tok, a):
    lane = fabric.current(sock)
    m.require((lane is not None) == (a.transport == "rdma"), "Transport mismatch")
    m.require(a.tokens == 128 and a.context == 32768 and not a.probe, "Use the benchmark preset")
    version = platform.mac_ver()[0]
    m.match(sock, {"macOS":version, "python":platform.python_version()})
    tasks = WARMUPS + ((compare.GARDEN,None),)*5
    rows = []
    path = Path(a.out)/f"{a.pair}-{a.transport}.jsonl"
    if not a.rank:
        path.parent.mkdir(parents=True, exist_ok=True)
        m.require(not path.exists(), "Pair already recorded. Pick a new pair ID")
    for index, (prompt,expected) in enumerate(tasks):
        if a.rank == 0:
            ids = m.encode(tok, prompt, a.context-a.tokens)
            n = len(ids)
            wire.send(sock, {"trial":index,"length":n})
        else:
            h,b = wire.recv(sock)
            n = h.get("length")
            m.require(not b and h == {"trial":index,"length":n}, "Unexpected test case")
        m.require(type(n) is int and n == (29,28,42)[min(index,2)], "Prompt length differs from the baseline")
        stage.reset(m.reserve_for(n, a, False))
        m.mx.reset_peak_memory()
        before = sample(m, lane)
        m.match(sock, {"start":index})
        io0 = m.io_totals()
        if a.rank == 0:
            output,answer,ttft,decode = m.drive(sock,stage,tok,ids,a,n,False)
            k = len(output)
            if expected:
                m.require(expected in answer.casefold(), "Warmup answer failed")
            else:
                m.require(k == 128, "Garden output ended before the cap")
        else:
            m.serve(sock,stage,a,n,False)
        io1 = m.io_totals()
        after = sample(m,lane)
        stats = dict(sent=after["sent"]-before["sent"], received=after["received"]-before["received"],
                     frames=after["frames"]-before["frames"], delta=after["swapouts"]-before["swapouts"],
                     pressure=after["pressure"], peak_mlx_B=after["peak"],
                     disk_read_B=io1[1]-io0[1], pageins=io1[0]-io0[0], trial=index)
        peer,payload = fabric.exchange(sock,a.rank,stats)
        m.require(not payload and peer.keys()==stats.keys() and all(type(v) is int and v>=0 for v in peer.values())
                  and peer["trial"]==index and peer["pressure"]==1 and peer["delta"]==0
                  and peer["frames"] == stats["frames"] and peer["sent"] == stats["received"]
                  and peer["received"]==stats["sent"], "Peer telemetry or byte counters do not match")
        if a.rank==0:
            m.require((stats["frames"]==k and stats["sent"]>0 and stats["received"]==k*12) if lane
                      else (stats["frames"]==stats["sent"]==stats["received"]==0), "Wrong RDMA byte or frame count")
            if expected is None:
                row=dict(transport=a.transport, backend="jaccl" if lane else "tcp", model=compare.MODEL,
                         pair_id=a.pair, layout=a.digest, versions=a.versions, macos=version,
                         python=platform.python_version(), runner_sha256=a.runner,
                         context=a.context, cap=a.tokens, trial=index-1, input_tokens=n, output_tokens=k,
                         prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), input_sha256=digest(ids),
                         output_sha256=digest(output), ttft_s=ttft, decode_tps=(k-1)/decode,
                         swapouts_delta=stats["delta"]+peer["delta"],
                         pressure_ok=stats["pressure"]==peer["pressure"]==1,
                         rdma_bytes=stats["sent"]+stats["received"], controller=stats, worker=peer)
                compare.validate(row,a.transport)
                rows.append(row)
                print(f"Trial {row['trial']}/5  {row['backend']}  {ttft:.3f}s first  "
                      f"{row['decode_tps']:.2f} tok/s  {row['rdma_bytes']:,} logical RDMA bytes",flush=True)
        m.match(sock, {"verified":index})
    m.check_ram(report=True)
    m.match(sock, {"benchmark_complete":len(tasks)})
    if a.rank==0:
        m.require(len(rows)==5, "Incomplete benchmark")
        with path.open("x",encoding="utf-8") as fp:
            for row in rows:
                fp.write(json.dumps(row,allow_nan=False)+"\n")
            fp.flush()
            os.fsync(fp.fileno())
        print("Verified trials saved to", path,flush=True)
        other = path.with_name(f"{a.pair}-{'tcp' if lane else 'rdma'}.jsonl")
        if other.exists():
            print(compare.markdown(compare.compare(other if lane else path, path if lane else other)), flush=True)
