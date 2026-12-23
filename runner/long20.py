"""One 512-token warmup, then full retrieval on four prompt lengths."""
import sys, os, hashlib, json, platform
from pathlib import Path
import split, fabric, benchmark
rank, mode, tag = sys.argv[1:4]
assert rank in ("0", "1") and mode in ("tcp", "rdma") and tag.isalnum()
root = Path("results")
root.mkdir(exist_ok=True)
dest = root / f"{tag}-{mode}-rank{rank}.jsonl"
assert not dest.exists()
runner = fabric.source_hash()
assert runner == "4941b83fa96a2df6f11dd0f05716462576bcd201652d43c3483569b3ee403bbd"
controller, worker = split.drive, split.serve
def record(sock, stage, tok, ids, args, length, synthetic):
    assert not synthetic
    lane = fabric.current(sock)
    assert bool(lane) == (mode == "rdma")
    c0 = (lane.frames,lane.sent,lane.received) if lane else (0,0,0)
    start = split.io_totals()
    if rank == "0":
        output,answer,first,elapsed = controller(sock,stage,tok,ids,args,length,False)
    else:
        worker(sock,stage,args,length,False)
    end = split.io_totals()
    split.check_ram()
    counters = (lane.frames,lane.sent,lane.received) if lane else (0,0,0)
    frames,tx,rx = [i-j for i,j in zip(counters,c0)]
    row = dict(rank=int(rank),mode=mode,runner=runner,layout=args.digest,versions=args.versions,macos=platform.mac_ver()[0],length=length,cap=args.tokens,window=args.context,frames=frames,tx=tx,rx=rx,read=end[1]-start[1],pageins=end[0]-start[0],peak=split.mx.get_peak_memory(),swapouts=split.memory()[1]-split.original_outs,pressure=split.memory()[3])
    if rank == "0":
        row.update(ttft=first,tps=(len(output)-1)/elapsed,generated=len(output),answer=answer,insha=benchmark.digest(ids),outsha=benchmark.digest(output))
    with dest.open("a") as f:
        print(json.dumps(row,allow_nan=False),file=f)
    print("RECORDED",length,"frames",frames,"read",row["read"],"swapouts",row["swapouts"],flush=True)
def remote(sock, stage, args, length, synthetic):
    return record(sock,stage,None,None,args,length,synthetic)
split.drive,split.serve = record,remote
split.main(argv=[rank,*sys.argv[4:],"--run","--context","67584","--tokens","96","--transport",mode,"--recall","512,8192,16384,32768,65536"])
