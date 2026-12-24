"""Launch the isolated NemoSplit overlay without changing either Mac's network."""
from pathlib import Path
import argparse
import os
import platform
import subprocess
import sys

import fabric
import wire

HERE = Path(__file__).resolve().parent
APPS = Path.home()/"Applications"
STANDALONE = APPS/"NemoSplit"


def get_local():
    return subprocess.check_output(["/usr/sbin/ipconfig","getifaddr","bridge0"],
                                   text=True, timeout=5).strip()


def session_env(mode):
    env = os.environ.copy()
    for key in ("PYTHONHOME","VIRTUAL_ENV"):
        env.pop(key,None)
    env.update(PYTHONPATH=os.pathsep.join((str(HERE),str(STANDALONE))),
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", MLX_METAL_FAST_SYNCH="0",
               EXO_FAST_SYNCH="false", NEMO_TRANSPORT=mode)
    return env


def python_path():
    path = STANDALONE/"venv/bin/python"
    fabric.require(path.is_file(), "Missing installed runtime "+str(path))
    return str(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("check","link","probe","bench","long","recall","chat"))
    p.add_argument("rank",type=int,nargs="?",choices=(0,1))
    p.add_argument("peer",nargs="?",help="Other Mac's current bridge0 IPv4 address")
    p.add_argument("mode",nargs="?",choices=("tcp","rdma"))
    p.add_argument("pair",nargs="?",help="Matched pair ID for bench or alphanumeric tag for long")
    p.add_argument("--prefill", choices=("serial", "pipeline"), default="serial")
    p.add_argument("--cut", type=int, default=20, choices=range(18, 23))
    p.add_argument("--context", type=int, choices=(32768,65536), default=32768)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--keep-loaded", action="store_true")
    a = p.parse_args()
    if a.action != "chat" and (a.cut, a.context, a.temperature, a.top_p, a.keep_loaded) != (20,32768,0,1,False):
        p.error("Custom loading and sampling settings are for chat")
    if a.prefill != "serial" and a.action not in ("chat", "recall"):
        p.error("Use --prefill pipeline with chat or recall")
    if a.action != "check" and (a.rank is None or not a.peer or not a.mode
                                or ((a.action in ("bench","long")) != bool(a.pair))):
        p.error("Expected ACTION RANK PEER tcp|rdma followed by an ID for bench or a tag for long")
    if a.action == "long":
        import long20
        try:
            long20.preflight(a.rank, a.mode, a.pair)
        except ValueError as exc:
            p.error(str(exc))
    if sys.platform!="darwin":
        p.error("The live runner requires macOS on Apple silicon")
    os.umask(0o077)
    if a.action=="check":
        print("macOS",platform.mac_ver()[0],"bridge0",get_local(),flush=True)
        print("Runner",fabric.source_hash(),flush=True)
        print("MLX-compatible RDMA port",fabric.discover(),flush=True)
        return
    local = get_local()
    wire._bridge_index(a.rank,local,a.peer)
    if a.mode=="rdma":
        print("MLX-compatible RDMA port",fabric.discover(),flush=True)
    if a.action=="long":
        cmd=[python_path(),"-Bsu",str(HERE/"long20.py"),str(a.rank),a.mode,a.pair,local,a.peer]
        return os.execve(cmd[0],cmd,session_env(a.mode))
    if a.action=="link":
        os.environ["MLX_METAL_FAST_SYNCH"]="0"
        import mlx.core as mx
        import split
        with wire.connect(a.rank,local,a.peer) as sock:
            split.match(sock,{"link":a.mode, "runner":fabric.source_hash(),"mlx":mx.__version__})
            with fabric.active(sock,a.mode,a.rank,mx):
                split.match(sock,{"ready":a.mode})
        print("Link check passed",a.mode,flush=True)
        return
    cmd=[python_path(),"-Bsu",str(HERE/"split.py"),str(a.rank),local,a.peer,
         "--transport",a.mode,"--context",str(a.context),"--prefill",a.prefill]
    if a.action=="bench":
        cmd+=["--run","--tokens","128","--pair",a.pair,"--out",str(HERE/"results")]
    elif a.action=="chat":
        cmd+=["--run","--interactive","--tokens","2048", "--cut",str(a.cut),
              "--temperature",str(a.temperature),"--top-p",str(a.top_p)]
        if a.keep_loaded:
            cmd.append("--keep-loaded")
    elif a.action=="recall":
        cmd+=["--run","--tokens","96","--recall","8192,16384"]
    else:
        cmd+=["--probe"]
    os.execve(cmd[0],cmd,session_env(a.mode))


if __name__=="__main__":
    main()
