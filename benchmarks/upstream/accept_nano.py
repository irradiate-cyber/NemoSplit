"""Local validation only. Run from a separate checkout, never an installed app."""

import argparse
from contextlib import ExitStack
import hashlib
from importlib.metadata import version
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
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


def watch(before, finished):
    deadline = time.monotonic() + 180
    while not finished.wait(0.4):
        try:
            available, outs, pressure = memory()
            if pressure != 1 or outs != before or time.monotonic() >= deadline:
                report(stop=True, pressure=pressure, swapouts=outs-before, available=available)
                os._exit(70)
        except Exception as exc:
            report(stop=True, monitor_error=str(exc))
            os._exit(71)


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
        threading.Thread(target=watch, args=(before, finished), daemon=True).start()
        with tempfile.TemporaryDirectory() as name, ExitStack() as resources:
            hostfile = Path(name) / "ring.json"
            hostfile.write_text(json.dumps([[f"{ip}:{args.port}"] for ip in args.hosts]))
            os.environ.update(MLX_RANK=str(args.rank), MLX_HOSTFILE=str(hostfile))
            group = mx.distributed.init(backend="ring", strict=True)
            if group.rank() != args.rank or group.size() != 2:
                raise RuntimeError("Unexpected MLX ring")
            report(ring=True, rank=args.rank)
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
    run(cli.parse_args())
