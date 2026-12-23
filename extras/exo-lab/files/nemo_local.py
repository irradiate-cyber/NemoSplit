"""Local EXO/NemoSplit entry point. Keep EXO's normal data and discovery off."""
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


async def verify():
    cards=await get_model_cards()
    card=next(c for c in cards if c.model_id==MODEL)
    if (card.storage_size.in_bytes,card.n_layers,card.context_length)!=(53281895292,40,32768):
        raise ValueError("Unexpected card")
    if LocalNemoAPI.chat_completions is not API.chat_completions:
        raise ValueError("Wrong API")
    print("EXO fd707de",API.chat_completions.__qualname__,"card",card.family,card.n_layers,"layers",card.context_length,"context")


async def serve(pipeline,smoke,lan=None):
    api=LocalNemoAPI(pipeline,lan=lan)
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
        if lan:
            print(f"HTTPS API bound to {host}, use https://{lan.server_ip}:{PORT}/v1 "
                  "(API only, idle shutdown after 165s)", flush=True)
        else:
            print(f"EXO local API http://127.0.0.1:{PORT}/ (idle shutdown after 165s)", flush=True)
        if smoke:
            import probe
            await asyncio.to_thread(probe.check,MODEL,PORT)
        else:
            while not task.done() and not pipeline.failed and not api.closing:
                if not api.busy:
                    if time.monotonic()-pipeline.last>165:
                        break
                    if select.select([pipeline.sock],[],[],0)[0]:
                        pipeline.failed=True
                        break
                await asyncio.sleep(.3)
    finally:
        server.should_exit=True
        await task
    if pipeline.failed:
        raise RuntimeError("NemoSplit peer or generation failed. Restart both stages.")


def main():
    asyncio.run(verify())
    if sys.argv[1:]==["--check"]:
        return
    sys.path.append(str(ROOT.parent / "NemoSplit"))
    import split
    if len(sys.argv)<4 or sys.argv[1] not in ("--test","--serve"):
        raise SystemExit("Expected --test or --serve followed by local and peer bridge addresses")
    smoke=sys.argv[1]=="--test"
    lan=None
    if len(sys.argv)>4:
        if smoke:
            raise SystemExit("--test is loopback only")
        from lan import parse_args
        lan=parse_args(sys.argv[4:],port=PORT)
    sys.argv=["split.py","0",*sys.argv[2:4],"--run","--tokens","2048","--context","32768"]
    def ready(sock,stage,tok,args):
        pipeline=NemoPipeline(split,sock,stage,tok,args)
        try:
            asyncio.run(serve(pipeline,smoke,lan))
        finally:
            pipeline.close()
    split.main(on_ready=ready)


if __name__=="__main__":
    main()
