"""Synthetic answers only. Verifies the EXO HTTP integration, never model quality."""
import asyncio
import time
import nemo_local
from exo.api.types.api import Usage, PromptTokensDetails, CompletionTokensDetails, GenerationStats
from exo.shared.types.memory import Memory
from exo.shared.types.chunks import TokenChunk
from exo.shared.types.commands import TextGeneration
from exo.worker.engines.mlx.nemosplit import PromptError


class Fake:
    failed=False
    last=time.monotonic()
    async def generate(self,command):
        assert isinstance(command,TextGeneration)
        params=command.task_params
        txt=params.chat_template_messages[-1]["content"]
        if len(txt)>100000:
            raise PromptError("too long")
        if params.bench:
            await asyncio.sleep(1.5)
        k=8400 if params.bench else 42
        return TokenChunk(model=params.model,
            text="ORBIT-716" if params.bench else ("Tokyo" if params.stream else "391"),
            token_id=1, finish_reason="stop",usage=Usage(prompt_tokens=k,completion_tokens=2,total_tokens=k+2,
            prompt_tokens_details=PromptTokensDetails(), completion_tokens_details=CompletionTokensDetails()),
            stats=GenerationStats(prompt_tps=1,generation_tps=1,prompt_tokens=k,generation_tokens=2,
            peak_memory_usage=Memory.from_bytes(100)))


if __name__=="__main__":
    print("OFFLINE • simulated model • no GPU performance measurements")
    asyncio.run(nemo_local.verify())
    asyncio.run(nemo_local.serve(Fake(),True))
