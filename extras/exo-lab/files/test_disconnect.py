"""Real local socket EOF and failed generation, with no MLX model."""
import asyncio
import socket
import time
import httpx
import nemo_local as lab
from exo.api.nemosplit import LocalNemoAPI,HOST,MODEL

class Broken:
    def __init__(self):
        self.sock,self.peer=socket.socketpair()
        self.last=time.monotonic()
        self.failed=False
    async def generate(self,command):
        raise EOFError("test worker stopped")
    def close(self):
        self.sock.close()
        self.peer.close()

async def check():
    await lab.verify()
    p=Broken()
    api=LocalNemoAPI(p)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),base_url="http://"+HOST) as client:
        res=await client.post("/local/unload",json={"unload":True})
        assert res.status_code==403
        res=await client.post("/v1/chat/completions",json={"model":MODEL,"messages":[{"role":"user","content":"test"}]})
        assert res.status_code==503 and p.failed
        assert (await client.get("/v1/models")).status_code==503
    p.close()
    p=Broken()
    p.peer.close()
    try:
        await asyncio.wait_for(lab.serve(p,False),timeout=6)
    except RuntimeError as exc:
        assert "peer or generation failed" in str(exc)
    else: raise AssertionError("Expected failure on EOF")
    finally:p.close()
    print("PASS simulated failure HTTP 503, idle socket EOF detected, server exits with error")

if __name__=="__main__":
    asyncio.run(check())
