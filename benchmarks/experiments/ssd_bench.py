"""Foreground oMLX 0.8.8 experiment for a single Mac with a NemoSplit installation.

Run while the paired runner and other model servers are unloaded. The default
test runs two warmups and five garden trials. Use --recall for the recall run.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
from time import perf_counter as clock

RUNTIME = Path.home() / "Applications/NemoSplit"
GARDEN = ("Write a detailed, numbered guide to caring for a vegetable garden, "
          "including 30 different practical tips. Give a paragraph for each tip.")


def digest(ids):
    return hashlib.sha256(struct.pack(f">{len(ids)}I", *ids)).hexdigest()


def main(recall):
    if sys.platform != "darwin":
        raise SystemExit("Run on the single Mac with NemoSplit installed.")
    sys.path.insert(0, str(RUNTIME))
    import split as s
    import omlx
    import mlx.core as mx
    from omlx.patches.mistral_large5.loading import load
    from omlx.patches import moe_expert_offload as o
    from omlx.patches.moe_offload_compat import moe_offload_compatibility

    p = Path((RUNTIME / "model-dir.txt").read_text(encoding="utf8").strip()).expanduser()
    s.require(p.is_absolute() and p.is_dir(), "Missing installed model directory")
    frac = 0.25
    s.original_outs = s.memory()[1]
    s.require(omlx.__version__ == "0.8.8" and mx.__version__ == "0.32.5"
              and mx.default_device() == mx.gpu, "Wrong runtime")
    ok, reason = moe_offload_compatibility(p)
    s.require(ok, reason)
    size = sum(x.stat().st_size for x in p.glob("*.safetensors"))
    need = o.estimate_offload_admission_bytes(p, size, frac)
    print("oMLX", omlx.__version__, "fraction", frac, "estimate", need, "staging", o.STAGING_AVAILABLE)
    s.require(0 < need < size and need+2e9 < mx.device_info()["max_recommended_working_set_size"], "Unsafe size")
    s.check_ram(need+2e9, True)
    mx.set_cache_limit(64*1024**2)
    start = clock()
    model, processor = load(p, lazy=True, load_vision=False, load_mtp=False)
    tok, lm = processor.tokenizer, model.language_model
    n = o.apply_moe_expert_offload(model, p, frac)
    s.require(n == lm.config.ffn_layer_types.count("moe") == 28, "Incomplete offload")
    s.require(o.materialize_offload_state(model) == n, "Missing slots")
    mx.eval(model.parameters())
    s.check_ram(report=True)
    print("Offloaded layers", n, "MLX bytes", mx.get_active_memory(), "load s", clock()-start)

    def run(i, prompt, length, expected=None):
        ids = s.recall_ids(tok, length) if recall else s.encode(tok, prompt, length)
        s.require(len(ids) == length, "Unexpected template")
        cache, out = lm.make_cache(), []
        mx.clear_cache()
        mx.reset_peak_memory()
        before = o.moe_offload_stats(model)
        io = s.io_totals()
        start = clock()
        for k in range(0, length-128, 128):
            s.check_ram()
            y = lm(mx.array([ids[k:k+128]], dtype=mx.int32), cache=cache, skip_logits=True)
            mx.eval(y.logits)
            if k % 1024 == 0:
                print("prefill", k+128, length)
        tail = ids[(length-1)//128*128:]
        for j in range(96 if recall else 128):
            if j % 4 == 0:
                s.check_ram()
            logits = lm(mx.array([out[-1:] if j else tail], dtype=mx.int32), cache=cache).logits[0, -1]
            s.require(mx.all(mx.isfinite(logits)).item(), "Nonfinite logits")
            out.append(int(mx.argmax(logits).item()))
            if j == 0:
                first = clock()
            if out[-1] == lm.config.eos_token_id:
                break
        end = clock()
        reads = s.io_totals()[1] - io[1]
        s.check_ram()
        after = o.moe_offload_stats(model)
        delta = {k: after[k]-before[k] for k in ("hits", "misses", "fetched_bytes")}
        text = tok.decode(out, skip_special_tokens=False).split("[/THINK]")[-1]
        s.require(expected in text.lower() if expected else len(out) == 128, "Wrong answer or short output")
        print(json.dumps(dict(trial=i, n=len(ids), tokens=len(out), ttft_s=first-start,
                              decode_tps=(len(out)-1)/(end-first), process_read_B=reads,
                              peak_B=mx.get_peak_memory(), input_sha256=digest(ids),
                              output_sha256=digest(out), **delta)))

    if recall:
        for i, length in enumerate([128, 2049, 8192]):
            run(i, None, length, "violet compass")
    else:
        run(-1, "What is 17 times 23? Reply with just the integer.", 29, "391")
        run(0, "What is the capital of Japan? Give only the city name.", 28, "tokyo")
        for trial in range(1, 6):
            run(trial, GARDEN, 42)
    print("Complete", o.moe_offload_stats(model))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recall", action="store_true")
    main(parser.parse_args().recall)
