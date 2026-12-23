"""Opt-in EXO text API mode. No mesh discovery or download routes."""
import asyncio

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from exo.api.main import API
from exo.api.types.api import BenchChatCompletionResponse
from exo.api.adapters.chat_completions import collect_chat_response
from exo.shared.constants import DASHBOARD_DIR
from exo.shared.types.commands import TextGeneration
from exo.worker.engines.mlx.nemosplit import PromptError

MODEL = "mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp"
PORT = 52417
HOST = f"127.0.0.1:{PORT}"


def validate(body):
    if not isinstance(body, dict):
        raise HTTPException(400, "Expected a JSON object")
    allowed = {"model","messages","max_tokens","temperature","reasoning_effort","stream","stream_options","n","use_prefix_cache"}
    if body.keys()-allowed or body.get("temperature",0)!=0 or body.get("n",1)!=1 or body.get("reasoning_effort","low")!="low" or body.get("use_prefix_cache"):
        raise HTTPException(400, "Text only. Greedy decoding, low reasoning, no tools or prefix cache.")
    if body.get("model") != MODEL:
        raise HTTPException(404, "Model not loaded here")
    limit = body.get("max_tokens",512)
    if type(limit) is not int or not 1 <= limit <= 2048:
        raise HTTPException(400, "max_tokens must be 1 to 2048")
    messages=body.get("messages")
    if not isinstance(messages,list) or not messages:
        raise HTTPException(400, "No messages")
    expected="user"
    for i,msg in enumerate(messages):
        if (not isinstance(msg,dict) or set(msg)!={"role","content"} or
            not isinstance(msg["content"],str) or not msg["content"].strip()):
            raise HTTPException(400,"Provide nonempty plain text only")
        if i == 0 and msg["role"] == "system":
            continue
        if msg["role"] != expected:
            raise HTTPException(400,"Alternate user and assistant after an optional system message")
        expected = "assistant" if expected=="user" else "user"
    if expected != "assistant":
        raise HTTPException(400, "End with a user message")


class LocalNemoAPI(API):
    """Share API._setup_text_routes and the original chat and bench handlers."""
    def __init__(self, pipeline, lan=None):
        self.pipeline=pipeline
        self.busy=False
        self.results={}
        self.closing=False
        self.app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
        self._setup_exception_handlers()
        self._setup_text_routes()
        if lan is None:
            self.app.get("/",response_model=None)(self.panel)

        @self.app.middleware("http")
        async def check_request(request, call_next):
            h=request.headers
            if lan is not None:
                rejection=lan.reject(request)
                if rejection is not None:
                    return rejection
            elif h.get("host")!=HOST or h.get("origin") not in (None, "http://"+HOST):
                return JSONResponse({"detail":"Local access only"},status_code=403)
            if request.method=="POST":
                if h.get("content-type","").split(";")[0].strip()!="application/json":
                    return JSONResponse({"detail":"JSON required"},status_code=415)
                length=h.get("content-length","")
                if not length.isdecimal() or len(length)>8 or int(length)>1048576 or "transfer-encoding" in h:
                    return JSONResponse({"detail":"Expected up to 1 MiB"},status_code=413)
                try:
                    body=await request.json()
                    if lan is None and request.url.path=="/local/unload":
                        if body!={"unload": True} or h.get("origin")!="http://"+HOST:
                            raise HTTPException(403,"Use the local panel")
                        if self.busy:
                            raise HTTPException(409,"Wait for the active request")
                        self.closing=True
                        return JSONResponse({"closing":True})
                    if self.closing:
                        raise HTTPException(503,"Unloading")
                    validate(body)
                except HTTPException as exc:
                    return await self.http_exception_handler(request,exc)
                except (ValueError,RecursionError):
                    return JSONResponse({"detail":"Invalid JSON"},status_code=400)
            response=await call_next(request)
            response.headers["Cache-Control"]="no-store"
            response.headers["X-Frame-Options"]="DENY"
            return response

    def panel(self):
        return FileResponse(DASHBOARD_DIR / "nemosplit.html")

    async def get_models(self,status: str|None=None):
        if self.pipeline.failed:
            raise HTTPException(503,"Peer unavailable")
        # This mode loads one card only, after the two-stage handshake.
        listed=await super().get_models(status=None)
        return listed.model_copy(update={"data":[m for m in listed.data if m.id == MODEL]})

    async def _resolve_and_validate_text_model(self,model_id):
        if model_id!=MODEL:
            raise HTTPException(404,"Incorrect model")
        if self.pipeline.failed:
            raise HTTPException(503,"Restart both stages")
        return model_id

    async def _send(self,command):
        if not isinstance(command,TextGeneration) or command.task_params.images:
            raise HTTPException(400,"Only text generation is available")
        if self.busy:
            raise HTTPException(409,"One generation is already in progress")
        self.busy=True
        try:
            chunk=await self.pipeline.generate(command)
            self.results[command.command_id]=chunk
            asyncio.get_running_loop().call_later(30,self.results.pop,command.command_id,None)
        except PromptError as error:
            raise HTTPException(400,str(error)) from error
        except (Exception,asyncio.CancelledError) as error:
            self.pipeline.failed=True
            print("Stage stopped:",type(error).__name__,str(error)[:170],flush=True)
            if isinstance(error,asyncio.CancelledError):
                raise
            raise HTTPException(503,"Stage stopped. Inspect both consoles and restart.") from error
        finally:
            self.busy=False

    async def _token_chunk_stream(self,command_id):
        # The first implementation buffers each reply through the final worker ACK.
        yield self.results.pop(command_id)

    async def _collect_text_generation_with_stats(self,command_id):
        stats=self.results[command_id].stats
        async for data in collect_chat_response(command_id,self._token_chunk_stream(command_id)):
            return BenchChatCompletionResponse.model_validate_json(data).model_copy(update={"generation_stats":stats})
        raise HTTPException(503,"No generation result")
