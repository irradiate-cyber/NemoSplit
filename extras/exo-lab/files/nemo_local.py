"""Local EXO/NemoSplit entry point. Keep EXO's normal data and discovery off."""
import argparse
import asyncio
import os
import sys
import select
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
os.environ.update(EXO_HOME=str(ROOT/"private"),EXO_RESOURCES_DIR=str(ROOT/"resources/nemosplit"),
                  EXO_DASHBOARD_DIR=str(ROOT/"dashboard/static"),EXO_OFFLINE="true",HF_HUB_OFFLINE="1")
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"deps"),str(ROOT/"backend")]
from exo.api.nemosplit import LocalNemoAPI, MODEL, PORT
from exo.api.main import API
from exo.shared.models.model_cards import get_model_cards
from exo.worker.engines.mlx.nemosplit import NemoPipeline
import uvicorn
from loguru import logger
logger.remove()
logger.add(sys.stderr,level="WARNING")
POLL_SECONDS = 5


async def verify():
    cards=await get_model_cards()
    card=next(c for c in cards if c.model_id==MODEL)
    if (card.storage_size.in_bytes,card.n_layers,card.context_length)!=(53281895292,40,32768):
        raise ValueError("Unexpected card")
    if LocalNemoAPI.chat_completions is not API.chat_completions:
        raise ValueError("Wrong API")
    print("EXO fd707de",API.chat_completions.__qualname__,"card",card.family,card.n_layers,"layers",card.context_length,"default context")


async def watch(api, pipeline, task):
    """Monitor idle stages, including when idle shutdown is explicitly disabled."""
    due = time.monotonic() + POLL_SECONDS
    timeout = api.settings["idle_seconds"]
    while not task.done() and not pipeline.failed and not api.closing:
        if not api.busy:
            now = time.monotonic()
            if timeout is not None and now - pipeline.last > timeout:
                break
            if select.select([pipeline.sock], [], [], 0)[0]:
                pipeline.failed = True
                break
            if now >= due:
                pipeline.engine.check_ram()
                due = now + POLL_SECONDS
        await asyncio.sleep(0.3)


async def serve(pipeline, smoke, lan=None, *, tools_enabled=False):
    api = LocalNemoAPI(pipeline, lan=lan, tools_enabled=tools_enabled)
    host=lan.bind if lan else "127.0.0.1"
    tls=lan.tls_kwargs if lan else {}
    server=uvicorn.Server(uvicorn.Config(api.app,host=host,port=PORT,proxy_headers=False,**tls,
                    access_log=False,log_level="warning",lifespan="off",ws="none",timeout_graceful_shutdown=6))
    task=asyncio.create_task(server.serve())
    try:
        while not server.started:
            if task.done():
                await task
                raise RuntimeError("EXO lab could not bind its local port")
            await asyncio.sleep(.05)
        idle = api.settings["idle_seconds"]
        lifetime = f"idle shutdown after {idle}s" if idle else "keep loaded"
        if lan:
            mode = "required" if lan.key_required else "OFF for every allowed client"
            print(f"HTTPS API bound to {host}, use https://{lan.server_ip}:{PORT}/v1 "
                  f"(API only, key {mode}, {len(lan.clients)} allowed addresses)", flush=True)
        else:
            print(f"EXO local panel http://127.0.0.1:{PORT}/", flush=True)
        print(f"{lifetime} | {api.settings['context']} context | tools {'on' if tools_enabled else 'off'}"
              " | Ctrl-C here to unload both Macs", flush=True)
        if smoke:
            import probe
            await asyncio.to_thread(probe.check, MODEL, PORT, api.settings["context"])
        else:
            await watch(api, pipeline, task)
    finally:
        api.closing = True
        server.should_exit=True
        await task
    if pipeline.failed:
        raise RuntimeError("NemoSplit peer or generation failed. Restart both stages.")


def options(argv):
    import lan
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--serve", action="store_true")
    mode.add_argument("--test", action="store_true", help="Run the local smoke test and exit")
    parser.add_argument("local", help="Controller bridge0 IPv4 (auto-detected by the launcher)")
    parser.add_argument("peer", help="Worker bridge0 IPv4")
    parser.add_argument("--context", choices=(32768, 65536), type=int, default=32768)
    parser.add_argument("--cut", choices=range(18, 23), type=int, default=20)
    parser.add_argument("--prefill", choices=("serial", "pipeline"), default="serial")
    parser.add_argument("--keep-loaded", action="store_true", help="Disable the 165s idle timeout on both stages")
    parser.add_argument("--tools", action="store_true", help="Allow sequential function proposals. Clients execute tools.")
    lan.add_options(parser)
    args = parser.parse_args(argv)
    network = args.bind or args.allow or args.allow_subnet or args.no_api_key
    if args.test and network:
        parser.error("--test is loopback only")
    policy = lan.policy_from_options(parser, args, port=PORT) if network else None
    return args, policy


def runtime_args(opts, config):
    argv = ["split.py", "0", opts.local, opts.peer, "--run", "--tokens", "2048",
            "--context", str(opts.context), "--cut", str(opts.cut), "--prefill", opts.prefill]
    if opts.keep_loaded:
        argv.append("--keep-loaded")
    model = (config / "model-dir.txt").read_text(encoding="utf8").strip()
    if not model:
        raise ValueError("Missing installed model path")
    return [*argv, "--model", model]


def main():
    os.umask(0o077)
    if sys.argv[1:] == ["--check"]:
        asyncio.run(verify())
        return
    opts, lan = options(sys.argv[1:])
    asyncio.run(verify())
    config = ROOT.parent / "NemoSplit"
    if (config / "rank.txt").read_text().strip() != "0":
        raise SystemExit("The lab needs a controller installation.")
    # The installer places oMLX in this directory, outside the shared venv.
    # Keep our verified backend higher on sys.path for split, weights and wire.
    sys.path.append(str(config))
    import split
    sys.argv = runtime_args(opts, config)
    def ready(sock,stage,tok,args):
        pipeline=NemoPipeline(split,sock,stage,tok,args)
        try:
            asyncio.run(serve(pipeline, opts.test, lan, tools_enabled=opts.tools))
        finally:
            pipeline.close()
    split.main(on_ready=ready)


if __name__=="__main__":
    main()
