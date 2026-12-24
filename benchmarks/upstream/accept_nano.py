"""Local validation only. Run from a separate checkout, never an installed app."""

import argparse
from contextlib import ExitStack
import ctypes
import hashlib
from importlib.metadata import version
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import re
from statistics import median
import struct
import subprocess
import tempfile
import threading
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MLX_METAL_FAST_SYNCH"] = "0"
from omlx._torch_stub import install

install()
import mlx.core as mx
import omlx
from mlx_lm import utils
from omlx.cluster.inference_worker import (
    _measured_weight_bytes,
    _validate_loaded_stage,
    _validate_measured_weight_bytes,
)
from omlx.cluster.memory_guard import admission_budget, guard_rank_load, watch_rank_load
from omlx.cluster.jaccl_side_channel import init_cluster_group
from omlx.cluster.pipeline_compat import (
    install_pipeline_compatibility,
    pipeline_assignment_is_honored,
)
from omlx.cluster.planner import (
    NodeBudget,
    complete_model_layout,
    plan_proportional_pipeline,
)
from omlx.cluster.progressive_loading import progressive_sharded_load

MODEL = Path.home() / ".lmstudio/models/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp"


def report(**fields):
    print(json.dumps(fields, sort_keys=True), flush=True)


def memory():
    vm = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=5)
    page = int(re.search(r"page size of (\d+) bytes", vm)[1])
    counts = {k: int(v) for k, v in re.findall(r"^([^:\n]+):\s*(\d+)", vm, re.M)}
    available = page * sum(counts[k] for k in ("Pages free", "File-backed pages", "Pages purgeable"))
    pressure = int(subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"], timeout=5
    ))
    return available, counts["Swapouts"], pressure


def watch(before, finished, seconds):
    deadline = time.monotonic() + seconds
    while not finished.wait(0.4):
        try:
            available, outs, pressure = memory()
            if pressure != 1 or outs != before or time.monotonic() >= deadline:
                report(stop=True, pressure=pressure, swapouts=outs-before, available=available)
                os._exit(70)
        except Exception as exc:
            report(stop=True, monitor_error=str(exc))
            os._exit(71)


def connect(args, directory):
    hosts = [str(host) for host in args.hosts]
    if len(set(hosts)) != 2 or not all(host.is_link_local for host in args.hosts):
        raise ValueError("Use two distinct Thunderbolt Bridge link-local IPv4 addresses")
    if not 1024 <= args.port <= 65535:
        raise ValueError("Use an unprivileged port")
    local = subprocess.check_output(["/usr/sbin/ipconfig", "getifaddr", "bridge0"], text=True).strip()
    route = subprocess.check_output(["/sbin/route", "-n", "get", hosts[1-args.rank]], text=True)
    if local != hosts[args.rank] or re.findall(r"interface:\s+(\S+)", route) != ["bridge0"]:
        raise ValueError("Expected the dedicated Thunderbolt bridge route")
    for key in ("MLX_JACCL_COORDINATOR", "MLX_HOSTFILE", "MLX_IBV_DEVICES", "MLX_JACCL_RING",
                "JACCL_RANK", "JACCL_IBV_DEVICES", "JACCL_COORDINATOR", "JACCL_RING",
                "OMLX_COORDINATOR_ADDRESSES"):
        os.environ.pop(key, None)
    os.environ["MLX_RANK"] = str(args.rank)
    settings = Path(directory) / "peers.json"
    if args.backend == "jaccl":
        if not args.devices or not all(re.fullmatch(r"rdma_en[0-9]+", d) for d in args.devices):
            raise ValueError("Supply the two device names in rank order with --devices")
        device = args.devices[args.rank]
        state = subprocess.check_output(["ibv_devinfo", "-d", device, "-v"], text=True)
        if "PORT_ACTIVE" not in state or not re.search(r"GID\s*\[\s*\d+\s*\]\s*:\s*::ffff:", state, re.I):
            raise RuntimeError("Expected an active device with an IPv4-mapped GID")
        settings.write_text(json.dumps([[None, args.devices[0]], [args.devices[1], None]]))
        os.environ.update(MLX_IBV_DEVICES=str(settings), MLX_JACCL_COORDINATOR=f"{hosts[0]}:{args.port}")
    else:
        if args.devices:
            raise ValueError("RDMA devices are for JACCL only")
        settings.write_text(json.dumps([[f"{host}:{args.port}"] for host in hosts]))
        os.environ["MLX_HOSTFILE"] = str(settings)
    group = init_cluster_group(mx, backend=args.backend, strict=True)
    for candidate in (group, mx.distributed.init()):
        if candidate.rank() != args.rank or candidate.size() != 2:
            raise RuntimeError("Unexpected MLX group")
    if mx.distributed.all_gather(mx.array([args.rank], dtype=mx.int32)).tolist() != [0, 1]:
        raise RuntimeError("Default MLX group did not carry both ranks")
    probe = mx.full((1, 1, 3, 3072), args.rank + 1, dtype=mx.bfloat16)
    if args.rank:
        mx.eval(mx.distributed.send(probe, 0))
    else:
        probe = mx.distributed.recv_like(probe, 1)
    ok = int(mx.all(probe == 2).item())
    if mx.distributed.all_gather(mx.array([ok], dtype=mx.int32)).tolist() != [1, 1]:
        raise RuntimeError("Default group failed the BF16 stage transfer")
    report(backend=args.backend, rank=args.rank, strict=True, gathered=[0, 1], bf16=True)
    return group


def process_reads():
    values = (ctypes.c_uint64 * 20)()
    if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 2, ctypes.byref(values)):
        raise OSError("Cannot read process I/O")
    return values[18]


def digest(ids):
    return hashlib.sha256(struct.pack(f">{len(ids)}I", *ids)).digest()


def garden(model, tok, args, before):
    prompt = ("Write a detailed, numbered guide to caring for a vegetable garden, "
              "including 30 different practical tips. Give a paragraph for each tip.")
    cases = [("What is 17 times 23? Reply with just the integer.", 29, "391"),
             ("What is the capital of Japan? Give only the city name.", 28, "tokyo")]
    times, rates, outputs = [], [], []
    for i, (text, length, expected) in enumerate(cases + [(prompt, 42, None)] * 5, -1):
        rendered = tok.apply_chat_template([{"role":"user","content":text}], tokenize=False,
                                           add_generation_prompt=True, reasoning_effort="low")
        ids = tok.encode(rendered, add_special_tokens=False)
        if len(ids) != length or (i > 0 and digest(ids).hex() !=
                                 "9f683444dc7a191b50187cf4857dee8ef04fb13de2feada7c9d9a3068a18e85f"):
            raise ValueError("Prompt differs from the SSD benchmark")
        cache, out = model.make_cache(), []
        mx.clear_cache()
        mx.reset_peak_memory()
        if mx.distributed.all_gather(mx.array([i], dtype=mx.int32)).tolist() != [i, i]:
            raise RuntimeError("Trial mismatch")
        base = process_reads()
        start = time.perf_counter()
        for _ in range(128):
            logits = model(mx.array([out[-1:] if out else ids], dtype=mx.int32), cache=cache)[0, -1]
            if not mx.all(mx.isfinite(logits)).item():
                raise ValueError("Nonfinite logits")
            out.append(int(mx.argmax(logits).item()))
            if len(out) == 1:
                first = time.perf_counter()
            if out[-1] == 2:
                break
        end = time.perf_counter()
        reads = process_reads() - base
        peak = mx.get_peak_memory()
        _, after, pressure = memory()
        answer = tok.decode(out, skip_special_tokens=False).split("[/THINK]")[-1].lower()
        if len(out) < 2 or (expected not in answer if expected else len(out) != 128):
            raise ValueError("Wrong warmup answer or short generation")
        record = digest(ids) + digest(out) + struct.pack(">QQii", reads, peak, after-before, pressure)
        both = bytes(mx.distributed.all_gather(mx.array(list(record), dtype=mx.int32)).tolist())
        other = both[len(record):] if args.rank == 0 else both[:len(record)]
        if len(both) != 2*len(record) or other[:64] != record[:64]:
            raise RuntimeError("Ranks disagree on prompt or generated tokens")
        peer_reads, peer_peak, peer_swaps, peer_pressure = struct.unpack(">QQii", other[64:])
        if pressure != 1 or peer_pressure != 1 or after != before or peer_swaps:
            raise MemoryError("Pressure or swap guard stopped this run")
        rate = (len(out)-1)/(end-first)
        report(rank=args.rank, backend=args.backend, trial=i, n=length, tokens=len(out),
               ttft_s=first-start, decode_tps=rate, input_sha256=digest(ids).hex(),
               output_sha256=digest(out).hex(), process_read_B=reads, peer_read_B=peer_reads,
               peak_B=peak, peer_peak_B=peer_peak, swapouts=after-before, pressure=pressure,
               peer_swapouts=peer_swaps, peer_pressure=peer_pressure)
        if i > 0:
            times.append(first-start)
            rates.append(rate)
            outputs.append(digest(out).hex())
            print(f"{i} {times[-1]:.6f}s {rate:.6f} tok/s {reads}+{peer_reads} B read", flush=True)
        del cache, logits
    print(f"PASS {args.backend} rank {args.rank} median {median(times):.6f}s "
          f"{median(rates):.6f} tok/s, distinct hashes {len(set(outputs))}", flush=True)
    print(outputs[0], flush=True)


def run(args):
    if Path(omlx.__file__).resolve().parent != Path(__file__).resolve().parent / "omlx":
        raise RuntimeError("Expected oMLX source next to this script")
    if mx.default_device() != mx.gpu:
        raise RuntimeError("Expected Metal")
    report(rank=args.rank, omlx=omlx.__version__, mlx=mx.__version__,
           lm=version("mlx-lm"), vlm=version("mlx-vlm"))
    mx.set_cache_limit(64 * 1024**2)
    capacity = int(mx.device_info()["max_recommended_working_set_size"])
    root = args.model.expanduser().resolve(strict=True)
    layout = complete_model_layout(root)
    report(total=layout.total_weight_bytes, activation=layout.activation_bytes_per_token,
           kv=layout.kv_bytes_per_token_per_layer, supports=layout.supports_pipeline,
           reason=layout.unsupported_reason, metal=capacity)
    if (not layout.supports_pipeline or layout.layer_count != 40
            or layout.total_weight_bytes != 53_281_895_292
            or layout.activation_bytes_per_token != 18432
            or layout.kv_bytes_per_token_per_layer != 256):
        raise RuntimeError("Unexpected checkpoint layout or missing patch")
    plan = plan_proportional_pipeline(
        layout, [NodeBudget(str(i), capacity, rank=i) for i in (0, 1)], context_tokens=8192
    )
    stage = next(a for a in plan.assignments if a.rank == args.rank)
    if stage.layer_count != 20 or stage.ssd_weight_bytes:
        raise RuntimeError("Expected 20/20 in RAM")
    weights = stage.fixed_weight_bytes + stage.layer_weight_bytes
    tok = utils.load_tokenizer(root, {"trust_remote_code": False}, eos_token_ids=2)
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "What is 17 times 23? Reply only with the integer."}],
        tokenize=False, add_generation_prompt=True, reasoning_effort="low"
    )
    ids = tok.encode(prompt, add_special_tokens=False)
    available, before, pressure = memory()
    report(planned_weights=weights, interval=[stage.start_layer, stage.end_layer],
           available=available, pressure=pressure, swapouts_before=before, prompt_tokens=len(ids))
    with install_pipeline_compatibility(plan.assignments):
        if not pipeline_assignment_is_honored(root):
            raise RuntimeError("Unrecognized split contract")
        if not args.hosts:
            report(mode="metadata_only", rank=args.rank)
            return
        if pressure != 1 or available < int(weights * 0.95) or weights + 600_000_000 > capacity:
            raise MemoryError("Insufficient room on the Mac before load")
        ceiling = guard_rank_load(stage, rank=args.rank)
        budget = min(capacity, admission_budget(ceiling, role=stage.role))
        report(ceiling=ceiling, load_budget=budget)
        if budget <= 0:
            raise MemoryError("Rank memory ceiling unavailable")
        finished = threading.Event()
        threading.Thread(target=watch, args=(before, finished, 240 if args.garden else 180), daemon=True).start()
        with tempfile.TemporaryDirectory() as name, ExitStack() as resources:
            group = connect(args, name)
            if args.wire:
                wired = min(budget, capacity, stage.planned_weight_bytes + 600_000_000)
                previous = mx.set_wired_limit(wired)
                resources.callback(mx.set_wired_limit, previous)
                report(wire_bytes=wired, previous_wire_bytes=previous)
            with watch_rank_load(budget, rank=args.rank):
                model, tokenizer = progressive_sharded_load(str(root), pipeline_group=group)
            _validate_loaded_stage(model, stage)
            resident = _measured_weight_bytes(model)
            _validate_measured_weight_bytes(resident, stage)
            cache = model.make_cache()
            report(weights=resident, cache_entries=len(cache), rank=args.rank,
                   mlx_active=mx.get_active_memory())
            if resident != weights or len(cache) != 20:
                raise RuntimeError("Measured weights or cache length differ from plan")
            if tokenizer.encode(prompt, add_special_tokens=False) != ids:
                raise RuntimeError("Tokenizer changed")
            if args.garden:
                del cache
                garden(model, tokenizer, args, before)
                finished.set()
                return
            generated = []
            x = mx.array([ids])
            for _ in range(96):
                logits = model(x, cache=cache)[:, -1, :]
                token = int(mx.argmax(logits, axis=-1).item())
                if not mx.all(mx.isfinite(logits)).item():
                    raise ValueError("Nonfinite logits")
                if token == 2:
                    break
                generated.append(token)
                x = mx.array([[token]])
            digest = hashlib.sha256(json.dumps(generated).encode()).hexdigest()
            text = tokenizer.decode(generated, skip_special_tokens=False)
            _, after, pressure = memory()
            report(rank=args.rank, result=text, token_hash=digest, n=len(generated),
                   peak=mx.get_peak_memory(), swapouts=after-before, pressure=pressure)
            if (pressure != 1 or after != before or token != 2
                    or text.split("[/THINK]")[-1].strip() != "391"):
                raise RuntimeError("Generation or memory checks failed")
            finished.set()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--rank", type=int, required=True, choices=(0, 1))
    cli.add_argument("--hosts", nargs=2, type=IPv4Address, metavar=("IP0", "IP1"))
    cli.add_argument("--model", type=Path, default=MODEL)
    cli.add_argument("--port", type=int, default=52419)
    cli.add_argument("--wire", action="store_true")
    cli.add_argument("--garden", action="store_true")
    cli.add_argument("--backend", choices=("ring", "jaccl"), default="ring")
    cli.add_argument("--devices", nargs=2)
    run(cli.parse_args())
