"""NemoChonk oQ4e two-stage text inference. Explicitly started, short-lived CLI."""
import argparse
import ctypes
import gc
import os
from pathlib import Path
import re
import select
import socket
import subprocess
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from weights import Plan
from wire import connect, recv
import fabric
from fabric import send
from contextlib import nullcontext

DEFAULT = Path.home() / ".lmstudio/models/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp"
BASE = "language_model.model."
GB = 10**9
BLOCK = 128
MAX_CONTEXT = 524288
DEFAULT_CONTEXT = 32768
MAX_OUT = 2048


def io_totals():
    # macOS sys/resource.h, rusage_info_v2. Process-wide, not file-specific.
    buf = (ctypes.c_uint64 * 20)()
    proc = ctypes.CDLL("/usr/lib/libproc.dylib")
    if proc.proc_pid_rusage(os.getpid(), 2, ctypes.byref(buf)):
        raise OSError("Cannot read process page-in and disk counters")
    return buf[6], buf[18], buf[9]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def memory():
    raw = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    page = int(re.search(r"page size of (\d+) bytes", raw)[1])
    parts = {k: int(v.strip(". ")) for k, v in re.findall(r"^([^:\n]+):\s*([0-9.]+)", raw, re.M)}
    available = page * sum(parts[x] for x in ("Pages free", "File-backed pages", "Pages purgeable"))
    swap = subprocess.check_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"], text=True)
    used = float(re.search(r"used\s*=\s*([0-9.]+)", swap)[1])
    pressure = int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True))
    return available, parts["Swapouts"], used, pressure


def check_ram(need=0, report=False):
    avail, outs, swap, pressure = memory()
    if report:
        print(f"Free + file-backed + purgeable {avail/GB:.3f} GB, pressure {pressure}, swap {swap}, swapouts {outs}")
    if pressure != 1 or outs != original_outs:
        raise MemoryError(f"Stopped at pressure {pressure}, new system swapouts {outs-original_outs}. "
                          "Both stages will unload. Check other apps before restarting.")
    if avail < need:
        raise MemoryError(f"Available {avail/GB:.3f} GB, need {need/GB:.3f} GB with workspace")


def install(plan, cfg, prefix, layer, wrap=False):
    # Match oMLX 0.8.8 loading._quantize_model_for_weights with global names.
    w = plan.load(prefix)
    if wrap:
        parent = nn.Module()
        parent.part = layer
        layer = parent
        w = {"part." + k: v for k, v in w.items()}
    q = cfg.quantization
    default = {k: q[k] for k in ("mode", "bits", "group_size") if k in q}

    def predicate(path, module):
        if path + ".scales" not in w:
            return False
        key = prefix[:-1] if wrap else prefix + path
        return q.get(key, default)

    nn.quantize(layer, class_predicate=predicate)
    layer.load_weights(list(w.items()), strict=True)
    layer.eval()
    mx.eval(layer.parameters())
    return layer.part if wrap else layer


def validate_sampling(temperature, top_p):
    require(type(temperature) in (float, int) and 0 <= temperature <= 2
            and type(top_p) in (float, int) and 0 < top_p <= 1, "Invalid sampling settings")
    return float(temperature), float(top_p)


class Stage:
    sampling = (0.0, 1.0)
    sampler = None

    def __init__(self, plan, cfg, probe):
        self.cfg = cfg.text_config
        c = self.cfg
        self.rank = plan.rank
        self.layers = []
        specs = c.layer_specs()
        require(len(specs) == 40 and not c.tie_word_embeddings and c.num_residual_streams == 3
                and c.hidden_size == 3072 and c.vocab_size == 262144, "Unexpected model configuration")
        indices = list(plan.indices)
        if probe:
            # One recurrent block and one attention block per side, no quality claim.
            indices = sorted({next(i for i in indices if specs[i].is_linear_attention and specs[i].is_moe),
                              next(i for i in indices if not specs[i].is_linear_attention)})
        if self.rank == 0:
            self.embedding = install(plan, cfg, BASE + "embed_tokens.", nn.Embedding(c.vocab_size, c.hidden_size), True)
        else:
            self.norm = install(plan, cfg, BASE + "norm.", nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps), True)
            self.readout = install(plan, cfg, BASE + "wide_residual_readout.", WideResidualReadout(c.num_residual_streams), True)
            self.head = install(plan, cfg, "language_model.lm_head.", nn.Linear(c.hidden_size, c.vocab_size, bias=False), True)
        for i in indices:
            check_ram()
            layer = install(plan, cfg, BASE + f"layers.{i}.", MistralLarge5DecoderLayer(c, specs[i]))
            self.layers.append(layer)
            gc.collect()
            mx.clear_cache()
            print(f"Rank {plan.rank} layer {i:02d} loaded, MLX {mx.get_active_memory()/GB:.3f} GB")
        if not probe:
            require(mx.get_active_memory() >= plan.nbytes, "Allocated less than local weight bytes")
        check_ram(report=True)

    def reset(self, reserve):
        self.caches = []
        self.attention = []
        gc.collect()
        mx.clear_cache()
        def kv():
            c = KVCache()
            c.step = ((reserve + 255) // 256) * 256
            self.attention.append(c)
            return c
        self.caches = [ArraysCache(size=2) if l.is_linear_attention else
                       CacheList(kv(), kv()) if l.has_indexer else kv() for l in self.layers]

    def verify(self, offset, report=False):
        require(self.attention and all(c.offset == offset for c in self.attention), "KV offset mismatch")
        if report:
            nbytes = sum(c.keys.nbytes + c.values.nbytes for c in self.attention)
            slots = self.attention[0].keys.shape[2]
            print(f"KV position {offset}, slots {slots}, {nbytes:,} B ({nbytes//slots} B/token)")
            print(f"MLX live {mx.get_active_memory()/GB:.3f} GB, peak {mx.get_peak_memory()/GB:.3f} GB")

    def synthetic_gap(self, offset):
        # The rest of each array was zero-filled by KVCache. This is *only*
        # a storage and sparse-attention exercise, never a model response.
        for c in self.attention:
            require(c.offset == BLOCK and c.keys.shape[2] > offset, "Capacity test requires preallocation")
            c.offset = offset

    def embed(self, ids):
        x = self.embedding(mx.array([ids], dtype=mx.int32))
        return mx.broadcast_to(mx.expand_dims(x, -2), (1, len(ids), 3, self.cfg.hidden_size))

    def advance(self, streams, shared):
        h = streams[:, :, 0, :]
        fa = next(cache for l, cache in zip(self.layers, self.caches) if not l.is_linear_attention)
        sc = next(cache for l, cache in zip(self.layers, self.caches) if l.is_linear_attention)
        fa_mask = create_attention_mask(h, fa[0] if isinstance(fa, CacheList) else fa)
        ss_mask = create_ssm_mask(h, sc)
        for layer, cache in zip(self.layers, self.caches, strict=True):
            streams, shared = layer(streams, mask=ss_mask if layer.is_linear_attention else fa_mask,
                                    cache=cache, shared_topk_idx=shared)
            mx.eval(streams, cache.state)
        return streams, shared

    def configure(self, temperature, top_p):
        settings = validate_sampling(temperature, top_p)
        if settings == self.sampling:
            return
        self.sampler = None
        if settings[0]:
            from mlx_lm.sample_utils import make_sampler
            self.sampler = make_sampler(temp=settings[0], top_p=settings[1])
        self.sampling = settings

    def predict(self, streams):
        h = self.readout.read_normed(streams[:, -1:, :, :], self.norm)
        if self.cfg.unemb_logits_in_fp32:
            h = h.astype(mx.float32)
        logits = self.head(h)
        require(bool(mx.all(mx.isfinite(logits)).item()), "Nonfinite output")
        if self.sampler is None:
            return int(mx.argmax(logits[0, -1]).item())
        scores = logits[:, -1, :].astype(mx.float32)
        return int(self.sampler(scores - mx.logsumexp(scores, axis=-1, keepdims=True)).item())


def pack(streams, shared):
    dtype = {mx.bfloat16: "bf", mx.float16: "fp", mx.float32: "f32"}[streams.dtype]
    b = np.asarray(streams.view(mx.uint16) if dtype == "bf" else streams).tobytes()
    extra = 0
    if shared is not None:
        require(shared.ndim == 3 and shared.shape[:2] == streams.shape[:2], "Bad attention index shape")
        extra = shared.shape[-1]
        b += np.asarray(shared.astype(mx.int32)).tobytes()
    return {"kind": dtype, "count": streams.shape[1], "width": extra}, b


def unpack(meta, data, offset):
    n, width = meta["count"], meta["width"]
    require(type(n) is int and 0 < n <= BLOCK and type(width) is int and
            0 <= width <= min(8192, offset+n), "Bad activation dimensions")
    kind = meta["kind"]
    tp = {"bf": np.uint16, "fp": np.float16, "f32": np.float32}[kind]
    nbytes = n*3*3072*np.dtype(tp).itemsize
    require(len(data) == nbytes + 4*n*width, "Invalid activation length")
    x = mx.array(np.frombuffer(data[:nbytes], dtype=tp).reshape(1,n,3,3072))
    if kind == "bf":
        x = x.view(mx.bfloat16)
    idx = None
    if width:
        a = np.frombuffer(data[nbytes:], dtype=np.int32).reshape(1,n,width)
        require(int(a.min()) >= 0 and int(a.max()) < offset+n, "Bad activation index")
        idx = mx.array(a)
    return x, idx


def match(sock, msg):
    send(sock, msg)
    other, b = recv(sock)
    require(other == msg and not b, "Peer did not agree on the plan, runtime or protocol")

def block_size(pos):
    return BLOCK if pos < 131072 else 64


def transfer(sock, stage, ids, offset, last, step):
    # Keep just one pending prefill acknowledgement. Advance chunk B locally
    # while the peer evaluates A, then drain A before handing over B. Both
    # sides still evaluate all layers once, in order. Decode stays synchronous.
    pipeline = step == 0 and getattr(stage, "prefill", "serial") == "pipeline"
    streams, shared = stage.advance(stage.embed(ids), None)
    lane = fabric.current(sock)
    if lane is not None:
        require(streams.shape[1] == len(ids), "Activation count mismatch")
        token = lane.forward(streams, shared, offset, last, step, pipeline=pipeline)
        stage.verify(offset+len(ids))
        return token
    hdr, data = pack(streams, shared)
    end = offset + len(ids)
    if pipeline and offset:
        ack, raw = recv(sock)
        require(not raw and ack == {"next": offset, "step": 0}
                and type(ack["step"]) is int and type(ack["next"]) is int,
                "Invalid prefill acknowledgement")
    send(sock, dict(hdr, pos=offset, step=step, last=last), data)
    if pipeline and not last:
        stage.verify(end)
        return None
    reply, raw = recv(sock)
    require(not raw and type(reply.get("next")) is int and type(reply.get("step")) is int
            and reply["next"] == end and reply["step"] == step, "Peer cache mismatch")
    stage.verify(end)
    if not last:
        require("id" not in reply, "Premature decode")
        return None
    token = reply.get("id")
    require(type(token) is int and 0 <= token < 262144, "Invalid token")
    return token


def drive(sock, stage, tok, ids, args, length, synthetic):
    generated = []
    start = time.perf_counter()
    pos = 0
    while pos < length:
        check_ram()
        end = min(length, pos + block_size(pos))
        chunk = ids[:end-pos] if synthetic else ids[pos:end]
        token = transfer(sock, stage, chunk, pos, end == length, 0)
        pos = end
        if synthetic and pos == BLOCK:
            pos = length - 64
            stage.synthetic_gap(pos)
        if pos % 4096 == 0 or pos == length:
            print(f"{'Synthetic position' if synthetic else 'Prefill'} {pos}/{length} in {time.perf_counter()-start:.2f}s", flush=True)
    first = time.perf_counter()
    stage.verify(pos, True)
    if synthetic:
        require(token is not None, "No diagnostic result")
        send(sock, {"done":1})
        require(recv(sock) == ({"finished":1}, b""), "Missing diagnostic acknowledgement")
        print("Synthetic cache test only. Finite logits at position", pos)
        return
    for step in range(args.tokens):
        if step:
            if step % 4 == 0:
                check_ram()
            token = transfer(sock, stage, [token], pos, True, step)
            pos += 1
        generated.append(token)
        if args.interactive and (step == 0 or (step + 1) % 128 == 0):
            print(f"Generated {step+1} tokens…", flush=True)
        if token == stage.cfg.eos_token_id and not args.probe:
            break
    elapsed = time.perf_counter() - first
    send(sock, {"done": len(generated)})
    ack, b = recv(sock)
    require(ack == {"finished":len(generated)} and not b, "Missing final acknowledgement")
    if args.probe:
        print("PARTIAL PROBE ONLY. Tokens exchanged", len(generated))
    else:
        decoded = tok.decode(generated, skip_special_tokens=False)
        answer = decoded.split("[/THINK]")[-1].removesuffix("</s>").strip()
        if "[THINK]" in answer:
            answer = "(No final answer within the output limit.)"
        print("Answer")
        print("".join(ch for ch in answer if ch.isprintable() or ch in "\n\t"))
        n = len(generated)
        reason = "eos" if generated[-1] == stage.cfg.eos_token_id else "limit"
        print(f"Output {n} ({reason}), first {first-start:.3f}s, decode {(n-1)/max(elapsed,1e-6):.2f} tok/s")
        return generated, answer, first-start, elapsed


def serve(sock, stage, args, length, synthetic):
    offset = 0
    step = 0
    lane = fabric.current(sock)
    while True:
        hdr, b = (lane.header(), b"") if lane is not None else recv(sock)
        if hdr == {"done": step} and step and not b:
            check_ram(report=True)
            send(sock, {"finished": step})
            print("Rank 1 acknowledged", step, "steps")
            return
        size = 1 if step else min(block_size(offset), length-offset)
        last = offset + size >= length
        require(hdr.get("pos") == offset and hdr.get("step") == step and
                step < (1 if synthetic else args.tokens) and hdr.get("count") == size
                and hdr.get("last") is last, "Invalid block sequence")
        if step % 4 == 0:
            check_ram()
        x, shared = lane.tensors(hdr) if lane is not None else unpack(hdr, b, offset)
        offset += x.shape[1]
        out, _ = stage.advance(x, shared)
        stage.verify(offset, offset == length)
        reply = {"next":offset, "step":step}
        if last:
            reply["id"] = stage.predict(out)
            step += 1
        if lane is not None:
            lane.reply(reply)
        else:
            send(sock, reply)
        if synthetic and offset == BLOCK:
            offset = length - 64
            stage.synthetic_gap(offset)
        if offset % 4096 == 0 and not step:
            print("Worker cache position", offset, flush=True)


def encode(tok, prompt, max_prompt):
    ids = tok.apply_chat_template([{"role":"user","content":prompt}], tokenize=True,
                                  add_generation_prompt=True, reasoning_effort="low", return_dict=False)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    require(0 < len(ids) <= max_prompt and all(type(i) is int and 0 <= i < 262144 for i in ids),
            f"Got {len(ids)} tokens, limit {max_prompt} including the chat template. No truncation.")
    print("Prompt tokens", len(ids))
    return ids


def recall_ids(tok, target):
    # Deterministic filler of real token IDs, exact length including the chat template.
    base = encode(tok, "The special object in the archive is a violet compass. " +
                  "Read the intervening records. RECORDS_BEGIN RECORDS_END " +
                  "What is the special object in the archive? Reply with only its color and noun.",
                  target)
    sentinel = tok.encode(" RECORDS_END", add_special_tokens=False)
    offsets = [i for i in range(len(base)) if base[i:i+len(sentinel)] == sentinel]
    require(len(offsets) == 1, "Missing test insertion point")
    fill = tok.encode("".join(f" Record {i} describes a cedar tree near a river.\n" for i in range(400)),
                      add_special_tokens=False)
    cut = offsets[0]
    size = target - len(base)
    print(f"Retrieval test, exact input {target} tokens")
    return base[:cut] + (fill * (1 + size//len(fill)))[:size] + base[cut:]


def read_prompt(path):
    path = Path(path).expanduser()
    require(path.is_file() and path.stat().st_size <= 8*1024**2, "Choose a regular UTF-8 file up to 8 MiB")
    content = path.read_text(encoding="utf-8-sig").strip()
    require(content, "Empty prompt file")
    return content


def reserve_for(length, args, synthetic):
    require(type(length) is int and 0 < length <= args.context - (0 if synthetic else args.tokens),
            "Request outside configured context")
    if synthetic:
        require(length >= 4096 and length % 256 == 0, "Invalid synthetic length")
    return length if synthetic else length + args.tokens


def request_settings(header, data, seq):
    length = header.get("length")
    expected = {"request": seq, "length": length}
    temp, top_p = 0.0, 1.0
    if "temperature" in header and "top_p" in header:
        temp, top_p = validate_sampling(header["temperature"], header["top_p"])
        expected.update(temperature=temp, top_p=top_p)
    require(type(header.get("request")) is int and type(length) is int
            and header == expected and not data, "Wrong request sequence")
    return length, temp, top_p


def wait_idle(sock, interactive=False):
    # Only wait indefinitely between requests. Never extend wire frame deadlines.
    while True:
        ready = select.select([sock, sys.stdin] if interactive else [sock], [], [], 5)[0]
        check_ram()
        if ready:
            require(not interactive or sock not in ready, "Worker disconnected or sent unexpected data")
            return ready


def session(sock, stage, tok, args):
    seq = 0
    synthetic = bool(args.capacity_test)
    tests = args.capacity_test or args.recall
    persistent = getattr(args, "keep_loaded", False)
    if args.interactive and not args.rank:
        print("For long prompts enter :file followed by a UTF-8 file path. Include your question in the file.")
    while True:
        if not args.rank:
            if tests:
                prompt = "test" if seq < len(tests) else ""
            elif args.interactive:
                label = "blank exits" if persistent else "blank exits, 3 min timeout"
                print(f"New question ({label})> ", end="", flush=True)
                ready = wait_idle(sock, True) if persistent else select.select([sys.stdin], [], [], 180)[0]
                prompt = sys.stdin.readline().strip() if ready else ""
                if not sys.stdin.isatty():
                    print()
            else:
                prompt = "" if seq else (read_prompt(args.file) if args.file else args.prompt.strip())
            if not prompt:
                send(sock, {"end": seq})
                break
            try:
                if args.interactive and sys.stdin.isatty() and prompt.startswith(":file "):
                    prompt = read_prompt(prompt[6:].strip().strip("\"'"))
                if synthetic:
                    ids = [3]*BLOCK
                elif args.recall:
                    ids = recall_ids(tok, tests[seq])
                else:
                    ids = encode(tok, prompt, args.context - args.tokens)
            except (ValueError, OSError) as err:
                if not args.interactive:
                    raise
                print(err)
                continue
            length = tests[seq] if synthetic else len(ids)
            temp, top_p = validate_sampling(getattr(args, "temperature", 0), getattr(args, "top_p", 1))
            send(sock, {"request": seq, "length": length, "temperature": temp, "top_p": top_p})
        else:
            if persistent:
                wait_idle(sock)
            h, b = recv(sock)
            if h == {"end":seq} and not b:
                break
            length, temp, top_p = request_settings(h, b, seq)
            stage.configure(temp, top_p)
        reserve = reserve_for(length, args, synthetic)
        if synthetic:
            require(seq < len(tests) and length == tests[seq], "Synthetic test mismatch")
            print("SYNTHETIC CAPACITY ONLY", length, flush=True)
        stage.reset(reserve)
        check_ram()
        mx.reset_peak_memory()
        match(sock, {"start":seq})
        prev = io_totals()
        if args.rank == 0:
            drive(sock, stage, tok, ids, args, length, synthetic)
        else:
            serve(sock, stage, args, length, synthetic)
        now = io_totals()
        print(f"Request {seq+1}: read {now[1]-prev[1]} B, pageins {now[0]-prev[0]}, footprint {now[2]/GB:.3f} GB")
        check_ram(report=True)
        seq += 1


def main(on_ready=None, link=None, argv=None):
    global mx, nn, np, ArraysCache, KVCache, CacheList, original_outs
    global MistralLarge5DecoderLayer, WideResidualReadout, create_attention_mask, create_ssm_mask
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rank", type=int, choices=[0,1])
    ap.add_argument("local")
    ap.add_argument("peer")
    ap.add_argument("--transport", choices=("tcp","rdma"), default=os.getenv("NEMO_TRANSPORT","tcp"))
    ap.add_argument("--pair", metavar="ID", help="Matched five-run garden benchmark")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--prefill", choices=("serial", "pipeline"), default="serial",
                    help="Overlap adjacent prompt chunks across the two stages")
    ap.add_argument("--cut", type=int, choices=range(18, 23), default=20)
    ap.add_argument("--keep-loaded", action="store_true", help="No idle timeout between interactive requests")
    ap.add_argument("--temperature", type=float, default=0.0, help="Controller only, zero is greedy")
    ap.add_argument("--top-p", type=float, default=1.0, help="Controller only, nucleus sampling")
    ap.add_argument("--model", type=Path, default=DEFAULT)
    ap.add_argument("--prompt", default="What is 17 times 23? Reply with just the integer.")
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--context", type=int, default=int(os.getenv("NEMO_CONTEXT", DEFAULT_CONTEXT)))
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--interactive", action="store_true", help="Independent questions, blank line exits")
    source.add_argument("--file", type=Path, help="Controller only, read one UTF-8 prompt")
    source.add_argument("--recall", type=lambda v:[int(n) for n in v.split(",")], help="Exact-length retrieval tests")
    source.add_argument("--capacity-test",type=lambda v:[int(n) for n in v.split(",")],
                        help="Synthetic KV allocation tests. Does not read or generate real text.")
    op = ap.add_mutually_exclusive_group(required=True)
    op.add_argument("--probe", action="store_true")
    op.add_argument("--plan", action="store_true")
    op.add_argument("--run", action="store_true")
    a = ap.parse_args(argv)
    require(a.transport in ("tcp","rdma"), "Invalid transport")
    if a.pair is not None:
        require(a.run and not (a.interactive or a.file or a.capacity_test or a.recall or on_ready)
                and a.prefill == "serial" and a.cut == 20 and a.tokens==128 and a.context==32768 and re.fullmatch(r"[A-Za-z0-9_-]{1,48}",a.pair),
                "Use --run --tokens 128 --context 32768 --pair ID for the benchmark")
    if a.transport == "rdma":
        require(os.getenv("MLX_METAL_FAST_SYNCH","0") == "0", "Set EXO_FAST_SYNCH=false for JACCL")
        os.environ["MLX_METAL_FAST_SYNCH"]="0"
        print("Active RDMA adapter", fabric.discover(),flush=True)
    require(not a.capacity_test or a.prefill == "serial", "Synthetic gaps require serial prefill")
    validate_sampling(a.temperature, a.top_p)
    if (a.temperature, a.top_p) != (0, 1):
        require(not (a.rank or a.probe or a.capacity_test or a.recall or getattr(a, "pair", None)),
                "Set sampling on the controller only, outside benchmarks")
    require(not a.keep_loaded or a.run and (a.interactive or on_ready), "Use keep-loaded with chat")
    if a.probe:
        a.tokens = 3
    require(1 <= a.tokens <= MAX_OUT, "Token count outside the test range")
    require(256 <= a.context <= MAX_CONTEXT and a.tokens < a.context, "Invalid total context or output reservation")
    if a.recall or a.capacity_test:
        require(not a.probe, "Use all layers for context tests")
        for target in (a.recall or a.capacity_test):
            reserve_for(target, a, bool(a.capacity_test))
    plan = Plan(a.model, a.rank, a.cut)
    print(f"Rank {a.rank}: {len(plan.keys)} weights, {plan.nbytes:,} B of {plan.total_bytes:,} B, layout {plan.digest[:20]}")
    require(53.27e9 < plan.total_bytes < 53.30e9 and (a.cut != 20 or 26.62e9 < plan.nbytes < 26.66e9), "Unexpected oQ4e layout")
    original_outs = memory()[1]
    check_ram(report=True)
    if a.plan:
        return
    import omlx
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask
    from mlx_lm.models.cache import ArraysCache, KVCache, CacheList
    from omlx.patches.mistral_large5.config import ModelConfig
    from omlx.patches.mistral_large5.language import MistralLarge5DecoderLayer, WideResidualReadout
    from omlx.patches.mistral_large5.processing import load_tokenizer
    from importlib.metadata import version
    v = [omlx.__version__, mx.__version__, version("mlx-lm"), version("mlx-vlm")]
    require(v[:2] == ["0.8.8","0.32.5"] and mx.default_device() == mx.gpu, "Unexpected runtime")
    print("oMLX, MLX, LM and VLM", *v)
    cfg = ModelConfig.from_dict(plan.config)
    print("Context",a.context,"output reservation",a.tokens,"block",BLOCK)
    tok = None
    if a.rank == 0:
        tok = load_tokenizer(plan.root, trust_remote_code=False)
    mx.set_cache_limit(64*1024**2)
    budget = int(mx.device_info()["max_recommended_working_set_size"])
    require(plan.nbytes + 600_000_000 < budget, "Device working set is too small")
    # At an uneven boundary conservatively allow space for all attention caches.
    kv_bytes = 5120 if a.cut == 20 else 10240
    need = 5_000_000_000 if a.probe else plan.nbytes + 600_000_000 + ((a.context+255)//256)*256*kv_bytes
    require(need <= budget, "Requested context exceeds the recommended GPU working set")
    check_ram(report=True)
    with (nullcontext(link) if link is not None else connect(a.rank, a.local, a.peer)) as sock:
        print("Thunderbolt bridge connected", "probe" if a.probe else "40-layer run")
        a.versions, a.digest, a.runner = v, plan.digest, fabric.source_hash()
        if a.keep_loaded:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        match(sock, {"cut":a.cut, "keep_loaded":a.keep_loaded, "digest":plan.digest, "versions":v, "probe":a.probe, "steps":a.tokens, "protocol":fabric.PROTOCOL,
                     "context":a.context, "prefill":a.prefill, "synthetic":a.capacity_test, "pair":a.pair, "transport":a.transport,
                     "runner":a.runner, "recall":a.recall})
        print("Transport requested", a.transport, "runner", a.runner[:16],flush=True)
        with fabric.active(sock, a.transport, a.rank, mx):
            run_stage(sock, a, plan, cfg, tok, need, budget, on_ready)


def run_stage(sock, a, plan, cfg, tok, need, budget, on_ready):
        # macOS can compress idle anonymous pages as individual layers load.
        # Require at least 95% of this stage up front and stop at any sign
        # of elevated pressure or new swapouts. This never changes system VM limits.
        check_ram(need if a.probe else int(plan.nbytes * 0.95), True)
        match(sock, {"preflight":True})
        # Keep MLX's wiring request within the recommended GPU working set.
        old = mx.set_wired_limit(min(budget, need))
        try:
            stage = Stage(plan, cfg, a.probe)
            stage.prefill = a.prefill
            print("Prompt prefill:", stage.prefill, flush=True)
            match(sock, {"ready":True})
            if a.pair:
                import benchmark
                benchmark.run(sys.modules[__name__], sock, stage, tok, a)
            else:
                (on_ready or session)(sock, stage, tok, a)
            print(f"Rank {a.rank} last request peak MLX {mx.get_peak_memory()/GB:.3f} GB")
            check_ram(report=True)
        finally:
            mx.synchronize()
            mx.set_wired_limit(old)


if __name__ == "__main__":
    main()

