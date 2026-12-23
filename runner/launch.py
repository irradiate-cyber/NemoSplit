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
NATIVE = APPS/"EXO-Native"
STANDALONE = APPS/"NemoSplit"


def get_local():
    return subprocess.check_output(["/usr/sbin/ipconfig","getifaddr","bridge0"],
                                   text=True, timeout=5).strip()


def session_env(mode, native=False):
    root = NATIVE/"src" if native else STANDALONE
    env = os.environ.copy()
    for key in ("PYTHONHOME","VIRTUAL_ENV","EXO_BOOTSTRAP_PEERS"):
        env.pop(key,None)
    env.update(PYTHONPATH=os.pathsep.join((str(HERE),str(root))),
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", MLX_METAL_FAST_SYNCH="0",
               EXO_FAST_SYNCH="false", NEMO_TRANSPORT=mode)
    return env


def python_path(native=False):
    path = (NATIVE if native else STANDALONE)/"venv/bin/python"
    fabric.require(path.is_file(), "Missing installed runtime "+str(path))
    return str(path)


def native_args(rank, local, peer, mode):
    dash = Path("/Applications/EXO.app/Contents/Resources/exo/_internal/dashboard")
    model = Path.home()/".lmstudio/models/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp"
    fabric.require((dash/"index.html").is_file() and model.is_dir()
                   and (NATIVE/"src/exo/worker/runner/nemo.py").is_file(),
                   "Install the matching EXO-Native fork and local checkpoint first")
    env = session_env(mode, True)
    env.update(EXO_HOME=str(NATIVE/"home"), EXO_RESOURCES_DIR=str(NATIVE/"resources"),
               EXO_DASHBOARD_DIR=str(dash), EXO_MODELS_READ_ONLY_DIRS=str(Path.home()/".exo/models"),
               EXO_NEMO_MODEL_DIR=str(model), EXO_NEMO_BRIDGE=local, EXO_NEMO_PEER=peer,
               EXO_LIBP2P_NAMESPACE="nemo-transport-v4-"+mode, EXO_API_BIND="127.0.0.1",
               EXO_OFFLINE="true", EXO_MAX_CONCURRENT_REQUESTS="1")
    args=[python_path(True),"-Bsu","-m","exo","--api-port","52418","--libp2p-port","52419",
          "--bootstrap-peers",f"/ip4/{peer}/tcp/52419","--offline","--no-batch"]
    if rank==0:
        args.append("--force-master")
    return args,env


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("check","link","probe","bench","recall","chat","exo"))
    p.add_argument("rank",type=int,nargs="?",choices=(0,1))
    p.add_argument("peer",nargs="?",help="Other Mac's current bridge0 IPv4 address")
    p.add_argument("mode",nargs="?",choices=("tcp","rdma"))
    p.add_argument("pair",nargs="?",help="Unique pair ID for the two matched benchmark passes")
    a = p.parse_args()
    if sys.platform!="darwin":
        p.error("The live runner requires macOS on Apple silicon")
    os.umask(0o077)
    if a.action=="check":
        print("macOS",platform.mac_ver()[0],"bridge0",get_local(),flush=True)
        print("Runner",fabric.source_hash(),flush=True)
        print("MLX-compatible RDMA port",fabric.discover(),flush=True)
        return
    if a.rank is None or not a.peer or not a.mode or ((a.action=="bench") != bool(a.pair)):
        p.error("Expected ACTION RANK PEER tcp|rdma and a pair ID only for bench")
    local = get_local()
    wire._bridge_index(a.rank,local,a.peer)
    if a.mode=="rdma":
        print("MLX-compatible RDMA port",fabric.discover(),flush=True)
    if a.action=="exo":
        cmd,env=native_args(a.rank,local,a.peer,a.mode)
        os.chdir(NATIVE)
        print("EXO-Native test profile on http://127.0.0.1:52418/",flush=True)
        os.execve(cmd[0],cmd,env)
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
         "--transport",a.mode,"--context","32768"]
    if a.action=="bench":
        cmd+=["--run","--tokens","128","--pair",a.pair,"--out",str(HERE/"results")]
    elif a.action=="chat":
        cmd+=["--run","--interactive","--tokens","2048"]
    elif a.action=="recall":
        cmd+=["--run","--tokens","96","--recall","8192,16384"]
    else:
        cmd+=["--probe"]
    os.execve(cmd[0],cmd,session_env(a.mode))


if __name__=="__main__":
    main()
