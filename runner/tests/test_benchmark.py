"""Two-rank benchmark integration using synthetic stages and local sockets.

Runs the real command sequence, controller and worker dispatch, digest checks,
file writer and comparison. Fake tensors, telemetry and clocks' measured test
durations do not represent Mac performance. Write only to temporary folders.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, redirect_stdout
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
from queue import Queue
import socket
import sys
from tempfile import TemporaryDirectory
from threading import local
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_fabric import FakeMLX
import benchmark
import compare
import fabric
import split


GARDEN_IDS = list(range(100, 142))
GENERATED = [71] * 128


def sha_tokens(ids):
    # Independent encoding of the controller's unsigned, big-endian 32-bit IDs.
    return hashlib.sha256(b"".join(i.to_bytes(4, "big") for i in ids)).hexdigest()


class Tokenizer:
    def __init__(self):
        self.prompts = []
        self.answers = []

    def apply_chat_template(self, messages, **opts):
        if opts != dict(tokenize=True, add_generation_prompt=True,
                        reasoning_effort="low", return_dict=False):
            raise AssertionError("Unexpected formatting options")
        prompt = messages[0]["content"]
        self.prompts.append(prompt)
        return {benchmark.WARMUPS[0][0]: [17] * 29, benchmark.WARMUPS[1][0]: [28] * 28,
                compare.GARDEN: GARDEN_IDS}[prompt].copy()

    def decode(self, ids, **opts):
        self.answers.append(list(ids))
        return "".join(chr(i) if i != 2 else "</s>" for i in ids)


class Stage:
    cfg = SimpleNamespace(eos_token_id=2)

    def __init__(self, rank, fault):
        self.rank = rank
        self.fault = fault
        self.reserves = []
        self.history = []

    def reset(self, reserve):
        self.reserves.append(reserve)
        self.history.append([])
        i = len(self.history)
        if i == 1:
            self.reply = iter([*map(ord, "390" if self.fault == "warmup" else "391"), 2])
        elif i == 2:
            self.reply = iter([*map(ord, "Tokyo"), 2])
        else:
            self.reply = iter([2] if self.fault == "short" else GENERATED)

    def embed(self, ids):
        return np.broadcast_to(np.array(ids, dtype=np.float16)[None, :, None, None],
                               (1, len(ids), 3, 3072))

    def advance(self, x, shared):
        if shared is not None:
            raise AssertionError("Unexpected sparse indices for a short request")
        self.history[-1].extend(x[0, :, 0, 0].astype(int).tolist())
        return x, None

    def verify(self, pos, report=False):
        if pos != len(self.history[-1]) or pos > self.reserves[-1]:
            raise AssertionError("Cache mismatch")

    def predict(self, x):
        return next(self.reply)


class PairedBenchmark(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory(dir=HERE)))
        self.log = self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(benchmark.platform, "mac_ver", return_value=("fixture", (), "")))
        self.enterContext(patch.object(fabric, "_deadline", lambda _: nullcontext()))
        self.enterContext(patch.object(split, "original_outs", 13, create=True))
        self.enterContext(patch.object(split, "np", np, create=True))

    def pair(self, mode, fault=None):
        queues = (Queue(), Queue())
        mx = [FakeMLX(rank, queues) for rank in (0, 1)]
        stages = [Stage(rank, fault) for rank in (0, 1)]
        tok = Tokenizer()
        tls = local()
        original_exchange = fabric.exchange

        def memory():
            swapped = fault == "swapped" and tls.rank == 1 and len(stages[1].history) == 3
            return 30_000_000_000, 13 + int(swapped), 0, 1

        def io_totals():
            tls.samples += 1
            return tls.samples * tls.rank, tls.samples * (4 + tls.rank), 0

        def exchange(sock, rank, header, data=b""):
            if fault == "stats" and rank == 1 and header.get("trial") == 2:
                header = dict(header, sent=header["sent"] + 1)
            return original_exchange(sock, rank, header, data)

        def launch(sock, rank):
            tls.rank, tls.samples = rank, 0
            args = SimpleNamespace(rank=rank, pair="fixture", transport=mode, out=self.folder,
                                   tokens=128, context=32768, probe=False, interactive=False,
                                   versions=["simulated"] * 4, digest="d" * 64, runner=fabric.source_hash())
            with sock, fabric.active(sock, mode, rank, mx[rank]):
                benchmark.run(split, sock, stages[rank], tok if not rank else None, args)

        def init(sock, rank, model):
            return fabric.Lane(model, model.group, rank)

        left, right = socket.socketpair()
        for s in (left, right):
            s.settimeout(5)
            if s.family == socket.AF_INET:
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        mx[0].reset_peak_memory = lambda: None
        mx[0].get_peak_memory = lambda: 1000 + tls.rank
        with left, right, patch.object(split, "mx", mx[0], create=True), \
             patch.object(split, "memory", memory), patch.object(split, "io_totals", io_totals), \
             patch.object(fabric, "initialize", init), patch.object(fabric, "exchange", exchange), \
             ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(launch, sock, rank) for rank, sock in enumerate((left, right))]
            # Raise the originating error rather than the other rank's EOF.
            for rank in ((1, 0) if fault == "swapped" else (0, 1)):
                tasks[rank].result(30)

        self.assertTrue(all(q.empty() for q in queues))
        self.assertEqual(tok.prompts, [w[0] for w in benchmark.WARMUPS] + [compare.GARDEN] * 5)
        self.assertEqual(tok.answers, [[51, 57, 49, 2], [84, 111, 107, 121, 111, 2]] + [GENERATED] * 5)
        for stage in stages:
            self.assertEqual(stage.reserves, [157, 156] + [170] * 5)
            self.assertEqual(stage.history[2:], [GARDEN_IDS + GENERATED[:-1]] * 5)
        self.assertEqual(stages[0].history, stages[1].history)
        return self.folder / f"fixture-{mode}.jsonl"

    def test_seven_requests_per_transport_generate_five_matched_trials(self):
        paths = [self.pair(mode) for mode in ("tcp", "rdma")]
        self.assertEqual(set(self.folder.iterdir()), set(paths))
        # 169 BF16-sized activations, 128 seven-int headers, a finish header
        # and 128 three-int responses. Warmup traffic is excluded.
        expected = 169 * 3 * 3072 * 2 + 129 * 7 * 4 + 128 * 3 * 4
        for mode, path in zip(("tcp", "rdma"), paths):
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([r["trial"] for r in rows], list(range(1, 6)))
            for row in rows:
                self.assertEqual(row["input_sha256"], sha_tokens(GARDEN_IDS))
                self.assertEqual(row["output_sha256"], sha_tokens(GENERATED))
                self.assertEqual(row["prompt_sha256"], compare.PROMPT)
                self.assertEqual(row["runner_sha256"], fabric.source_hash())
                self.assertEqual(row["macos"], "fixture")
                self.assertEqual(row["rdma_bytes"], expected if mode == "rdma" else 0)
                for field in ("ttft_s", "decode_tps"):
                    self.assertTrue(math.isfinite(row[field]) and row[field] > 0)
                self.assertEqual(row["controller"]["sent"], row["worker"]["received"])
                self.assertEqual(row["controller"]["received"], row["worker"]["sent"])
                for rank, who in enumerate(("controller", "worker")):
                    stats = row[who]
                    self.assertEqual(stats["trial"], row["trial"] + 1)
                    self.assertEqual(stats["peak_mlx_B"], 1000 + rank)
                    self.assertEqual(stats["disk_read_B"], 4 + rank)
                    self.assertEqual(stats["pageins"], rank)
                    self.assertEqual(stats["frames"], 128 if mode == "rdma" else 0)
                    self.assertEqual((stats["delta"], stats["pressure"]), (0, 1))
        result = compare.compare(*paths)
        self.assertEqual(result["input_sha256"], sha_tokens(GARDEN_IDS))
        self.assertEqual(len(result["pairs"]), 5)
        self.assertEqual(result["rdma"]["rdma_bytes_total"], 5 * expected)
        self.assertEqual(result["tcp"]["rdma_bytes_total"], 0)
        self.assertIn("Five matched garden trials", self.log.getvalue())

    def test_failed_requests_never_publish_a_record(self):
        for mode, fault, kind, message in [
            ("tcp", "warmup", ValueError, "Warmup answer failed"),
            ("rdma", "short", ValueError, "ended before the cap"),
            ("rdma", "stats", ValueError, "Peer telemetry"),
            ("tcp", "swapped", MemoryError, "swapouts"),
        ]:
            with self.subTest(mode=mode, fault=fault):
                with self.assertRaisesRegex(kind, message):
                    self.pair(mode, fault)
                self.assertFalse(list(self.folder.iterdir()))

    def test_existing_result_preserved(self):
        prior = self.folder / "fixture-tcp.jsonl"
        prior.write_text("keep")
        with self.assertRaisesRegex(ValueError, "already recorded"):
            self.pair("tcp")
        self.assertEqual(prior.read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
