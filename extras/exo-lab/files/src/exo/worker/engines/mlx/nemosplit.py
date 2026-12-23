"""Two local text stages. The unmodified remote peer is NemoSplit protocol 3."""
import asyncio
import time

from exo.api.types.api import CompletionTokensDetails, GenerationStats, PromptTokensDetails, Usage
from exo.shared.types.chunks import TokenChunk
from exo.shared.types.commands import TextGeneration
from exo.shared.types.memory import Memory


class PromptError(ValueError):
    pass


class NemoPipeline:
    """One controller. All MLX operations stay on the thread that loaded its weights."""
    def __init__(self, engine, sock, stage, tokenizer, args):
        self.engine, self.sock, self.stage = engine, sock, stage
        self.tok, self.args = tokenizer, args
        self.seq = 0
        self.failed = False
        self.last = time.monotonic()
        if args.rank != 0 or args.context != 32768 or args.tokens != 2048 or len(stage.layers) != 20:
            raise ValueError("Unsupported launch configuration")

    def close(self):
        if not self.failed:
            try:
                self.engine.send(self.sock, {"end": self.seq})
            except OSError:
                pass

    async def generate(self, command: TextGeneration) -> TokenChunk:
        m, sock, stage, tok = self.engine, self.sock, self.stage, self.tok
        params = command.task_params
        limit = params.max_output_tokens or 512
        try:
            ids = tok.apply_chat_template(params.chat_template_messages, tokenize=True,
                    add_generation_prompt=True, reasoning_effort="low", return_dict=False)
            if hasattr(ids, "keys"):
                ids = ids["input_ids"]
        except Exception as error:
            raise PromptError("The model rejected this message sequence") from error
        n = len(ids)
        if not (0 < n <= self.args.context - self.args.tokens) or not all(type(i) is int and 0 <= i < 262144 for i in ids):
            raise PromptError(f"Formatted prompt has {n} tokens. Limit 30720. No truncation.")
        m.check_ram()
        m.send(sock, {"request": self.seq, "length": n})
        stage.reset(n + self.args.tokens)
        m.check_ram()
        m.mx.reset_peak_memory()
        m.match(sock, {"start": self.seq})
        before = m.io_totals()
        start = time.perf_counter()
        pos = 0
        out = []
        while pos < n:
            m.check_ram()
            end = min(pos+m.block_size(pos), n)
            token = m.transfer(sock, stage, ids[pos:end], pos, end == n, 0)
            pos = end
            if pos % 4096 == 0:
                print(f"EXO prefill {pos}/{n}", flush=True)
            await asyncio.sleep(0)
        first = time.perf_counter()
        stage.verify(n, True)
        for step in range(limit):
            if step:
                if step % 4 == 0:
                    m.check_ram()
                token = m.transfer(sock, stage, [token], pos, True, step)
                pos += 1
            out.append(token)
            if token == stage.cfg.eos_token_id:
                break
            await asyncio.sleep(0)
        elapsed = time.perf_counter()-first
        k = len(out)
        m.send(sock, {"done": k})
        m.require(m.recv(sock) == ({"finished": k}, b""), "Missing peer acknowledgement")
        self.seq += 1
        after = m.io_totals()
        m.check_ram(report=True)
        self.last = time.monotonic()
        text = tok.decode(out, skip_special_tokens=False)
        # Return final content only. Count internal generation in total usage.
        answer = text.split("[/THINK]")[-1].removesuffix("</s>").strip()
        if "[THINK]" in answer:
            answer = ""
        thinking = 0
        if "[/THINK]" in text:
            # Find the boundary in generated token IDs even for multi-token markers.
            lo, hi = 1, k
            while lo < hi:
                mid = (lo + hi)//2
                if "[/THINK]" in tok.decode(out[:mid], skip_special_tokens=False):
                    hi = mid
                else:
                    lo = mid+1
            thinking = lo
        elif "[THINK]" in text:
            thinking = k
        usage = Usage(prompt_tokens=n, completion_tokens=k, total_tokens=n+k,
                      prompt_tokens_details=PromptTokensDetails(),
                      completion_tokens_details=CompletionTokensDetails(reasoning_tokens=thinking))
        stats = GenerationStats(prompt_tps=n/max(first-start,1e-6),
                  generation_tps=(k-1)/max(elapsed,1e-6), prompt_tokens=n, generation_tokens=k,
                  peak_memory_usage=Memory.from_bytes(int(m.mx.get_peak_memory())))
        print(f"EXO request {self.seq} peer ACK {k}, first {first-start:.3f}s, decode {stats.generation_tps:.2f} tok/s")
        print(f"Controller read {after[1]-before[1]} B, pageins {after[0]-before[0]}, footprint {after[2]/1e9:.3f} GB", flush=True)
        return TokenChunk(model=params.model, text=answer, token_id=out[-1], usage=usage,
                          finish_reason="stop" if out[-1]==stage.cfg.eos_token_id else "length",
                          stats=stats)
