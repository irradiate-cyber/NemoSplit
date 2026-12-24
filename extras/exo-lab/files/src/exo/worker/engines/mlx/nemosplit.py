"""Two text stages using the matching NemoSplit runtime on both Macs."""
import asyncio
import json
import time

from exo import nemo_tools
from exo.api.types import ToolCallItem
from exo.api.types.api import CompletionTokensDetails, GenerationStats, PromptTokensDetails, Usage
from exo.shared.types.chunks import TokenChunk, ToolCallChunk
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
        if (args.rank != 0 or args.context not in (32768, 65536) or args.tokens != 2048
                or args.cut not in range(18, 23) or len(stage.layers) != args.cut
                or args.prefill not in ("serial", "pipeline")):
            raise ValueError("Unsupported launch configuration")

    def close(self):
        if not self.failed:
            try:
                self.engine.send(self.sock, {"end": self.seq})
            except OSError:
                pass

    def encode(self, params):
        tok = self.tok
        effort = params.reasoning_effort or "low"
        if effort not in ("low", "medium", "high"):
            raise PromptError("Invalid reasoning effort")
        options = dict(add_generation_prompt=True, reasoning_effort=effort)
        if params.tools:
            options["tools"] = params.tools
        if effort != "low":
            # Check a fixed probe, never parse settings from user-controlled content.
            try:
                probe = tok.apply_chat_template([{"role": "user", "content": "ok"}],
                                                tokenize=False, **options)
                raw, end, _ = probe.rsplit("[MODEL_SETTINGS]", 1)[1].partition("[/MODEL_SETTINGS]")
                if not end or json.loads(raw).get("reasoning_effort") != effort:
                    raise ValueError("Unsupported template")
            except Exception as error:
                raise PromptError("This tokenizer did not apply the requested reasoning effort") from error
        try:
            ids = tok.apply_chat_template(params.chat_template_messages, tokenize=True,
                                          return_dict=False, **options)
            if hasattr(ids, "keys"):
                ids = ids["input_ids"]
        except Exception as error:
            raise PromptError("The model rejected this message sequence") from error
        n = len(ids)
        maximum = self.args.context - self.args.tokens
        if not (0 < n <= maximum) or not all(type(i) is int and 0 <= i < 262144 for i in ids):
            raise PromptError(f"Formatted prompt has {n} tokens. Limit {maximum}. No truncation.")
        return ids

    async def generate(self, command: TextGeneration) -> TokenChunk | ToolCallChunk:
        m, sock, stage, tok = self.engine, self.sock, self.stage, self.tok
        params = command.task_params
        limit = params.max_output_tokens or 512
        ids = self.encode(params)
        n = len(ids)
        m.check_ram()
        m.send(sock, {"request": self.seq, "length": n,
                      "temperature": 0.0 if params.temperature is None else params.temperature,
                      "top_p": 1.0 if params.top_p is None else params.top_p})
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
        if params.tools:
            try:
                call = nemo_tools.parse(answer, out[-1] == stage.cfg.eos_token_id,
                                        nemo_tools.definitions(params.tools))
            except nemo_tools.INPUT_ERRORS:
                raise PromptError("Invalid or incomplete model tool call") from None
            if call:
                item = ToolCallItem(name=call[0], arguments=call[1])
                return ToolCallChunk(model=params.model, tool_calls=[item], usage=usage, stats=stats)
        return TokenChunk(model=params.model, text=answer, token_id=out[-1], usage=usage,
                          finish_reason="stop" if out[-1]==stage.cfg.eos_token_id else "length",
                          stats=stats)
