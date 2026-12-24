"""Offline NemoSplit protocol tests.

Real session logic, cache offsets and wire framing on a local socket pair.
Model stages, storage for tensors, tokenization and OS telemetry are fakes.
No checkpoint, Metal runtime, network peer or third-party packages are needed.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import socket
from threading import Barrier
import struct
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import split


class FakeTokenizer:
    def __init__(self):
        self.decoded = []

    def encode(self, text, **_):
        return list(map(ord, text))

    def apply_chat_template(self, messages, **_):
        return [1] + self.encode(messages[0]["content"]) + [4]

    def decode(self, ids, **_):
        self.decoded.append(list(ids))
        return "test response"


class Tokens(list):
    @property
    def shape(self):
        return (1, len(self))


def pack_ids(ids, _):
    return {"count": len(ids)}, struct.pack(f"!{len(ids)}I", *ids)


def unpack_ids(meta, data, offset):
    if meta["pos"] != offset:
        raise AssertionError("Unpack position drifted")
    return Tokens(struct.unpack(f"!{meta['count']}I", data)), None


class FakeStage(split.Stage):
    def __init__(self, rank):
        self.cfg = NS(eos_token_id=2)
        self.rank = rank
        self.layers = [NS(is_linear_attention=True), NS(is_linear_attention=False, has_indexer=True)]
        self.reserves, self.requests, self.gaps, self.predictions = [], [], [], []

    def reset(self, reserve):
        # Exercise the runner's actual rounding and cache replacement logic.
        super().reset(reserve)
        self.requests.append([])
        self.reserves.append(reserve)
        for cache in self.attention:
            cache.keys = NS(shape=(1, 1, cache.step, 1), nbytes=2*cache.step)
            cache.values = NS(nbytes=2*cache.step)

    def embed(self, ids):
        return Tokens(ids)

    def advance(self, streams, shared):
        if shared is not None:
            raise AssertionError("Unexpected fake tensor")
        self.requests[-1].append((self.attention[0].offset, list(streams)))
        for cache in self.attention:
            cache.offset += len(streams)
            if cache.offset > cache.step:
                raise AssertionError("Cache overflow")
        return streams, None

    def synthetic_gap(self, offset):
        self.gaps.append(offset)
        super().synthetic_gap(offset)

    def predict(self, streams):
        self.predictions.append(self.attention[0].offset)
        return 100 + len(self.predictions)


def options(rank=0, **kwargs):
    settings = dict(rank=rank, context=8192, tokens=3, prompt="hello",
                    file=None, interactive=False, capacity_test=None, recall=None, probe=False)
    return NS(**{**settings, **kwargs})


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.log = StringIO()
        self.enterContext(redirect_stdout(self.log))
        self.enterContext(patch.multiple(
            split, create=True,
            KVCache=lambda: NS(offset=0), CacheList=lambda *x: list(x), ArraysCache=NS,
            check_ram=lambda *a, **k: None, io_totals=lambda: (0, 0, 0),
            mx=NS(clear_cache=lambda: None, reset_peak_memory=lambda: None,
                  get_active_memory=lambda: 0, get_peak_memory=lambda: 0),
        ))

    def pair(self):
        a, b = socket.socketpair()
        for s in (a, b):
            self.addCleanup(s.close)
            s.settimeout(3)
        return a, b

    def exchange(self, prefill="serial", **opts):
        client, server = self.pair()
        left, right = FakeStage(0), FakeStage(1)
        left.prefill = prefill
        tokenizer = FakeTokenizer()
        with patch.object(split, "pack", pack_ids), patch.object(split, "unpack", unpack_ids):
            with ThreadPoolExecutor(1) as ex:
                worker = ex.submit(split.session, server, right, None, options(1, **opts))
                try:
                    split.session(client, left, tokenizer, options(0, **opts))
                finally:
                    client.close()
                worker.result(timeout=5)
        self.assertEqual(left.requests, right.requests)
        self.assertEqual(left.gaps, right.gaps)
        self.assertEqual(left.reserves, right.reserves)
        self.assertFalse(left.predictions)
        return right, tokenizer

    def test_chunk_boundaries_preserve_all_tokens_until_decode(self):
        for n in (127, 128, 129, 256, 257, 2049, 4096):
            with self.subTest(n=n):
                prompt = "".join(chr(65 + i%26) for i in range(n-2))
                stage, tok = self.exchange(prompt=prompt, context=n+3)
                records = stage.requests[0]
                self.assertEqual([p for p, _ in records[:-2]], list(range(0, n, 128)))
                self.assertEqual([v for _, ids in records[:-2] for v in ids], [1]+tok.encode(prompt)+[4])
                self.assertEqual(records[-2:], [(n, [101]), (n+1, [102])])
                self.assertEqual(stage.predictions, [n, n+1, n+2])
                self.assertEqual(stage.reserves, [n+3])
                self.assertEqual(stage.attention[0].step, ((n+3+255)//256)*256)
                self.assertEqual(tok.decoded, [[101, 102, 103]])
                self.assertEqual(stage.gaps, [])

    def test_overlap_requires_concurrent_execution_and_preserves_tokens(self):
        # A serial controller cannot reach this barrier before the worker replies.
        barrier = Barrier(2, timeout=2)
        advance = FakeStage.advance

        def synchronized(stage, streams, shared):
            if (stage.rank, stage.attention[0].offset) in ((0, 128), (1, 0)):
                barrier.wait()
            return advance(stage, streams, shared)

        for n in (1, 126, 127, 254, 255, 2049):
            prompt = "x" * n
            baseline, expected = self.exchange(prompt=prompt)
            with patch.object(FakeStage, "advance", synchronized if n > 126 else advance):
                piped, actual = self.exchange(prompt=prompt, prefill="pipeline")
            self.assertEqual(baseline.requests, piped.requests)
            self.assertEqual(expected.decoded, actual.decoded)
            self.assertEqual(baseline.predictions, piped.predictions)

    def test_bad_pending_ack_aborts_before_sending_next_block(self):
        for ack in ({"next": 127, "step": 0}, {"next": 128, "step": 1},
                    {"next": 128, "step": False}, {"next": 128, "step": 0, "id": 7}):
            a, b = self.pair()
            stage = FakeStage(0)
            stage.prefill = "pipeline"
            stage.reset(256)
            with patch.object(split, "pack", pack_ids):
                self.assertIsNone(split.transfer(a, stage, [7]*128, 0, False, 0))
                split.recv(b)
                split.send(b, ack)
                with self.assertRaisesRegex(ValueError, "acknowledgement"):
                    split.transfer(a, stage, [7], 128, True, 0)

    def test_sampling_is_explicit_and_reset_for_new_requests(self):
        message = {"request": 0, "length": 3}
        self.assertEqual(split.request_settings(message, b"", 0), (3, 0.0, 1.0))
        for kw in (dict(temperature=1), dict(top_p=0.7), dict(foo=1),
                   dict(request=False), dict(length=3.0),
                   dict(temperature=True, top_p=1), dict(temperature=1, top_p=True),
                   dict(temperature=0, top_p=0), dict(temperature=2.1, top_p=0.5),
                   dict(temperature=float("nan"), top_p=1)):
            with self.assertRaises(ValueError):
                split.request_settings(message | kw, b"", 0)
        for data, seq in ((b"unwanted", 0), (b"", 1)):
            with self.assertRaises(ValueError):
                split.request_settings(message, data, seq)
        fake = NS(make_sampler=lambda **kw: kw)
        with patch.dict(sys.modules, {"mlx_lm.sample_utils": fake}):
            stage, _ = self.exchange(temperature=0.7, top_p=0.95)
            self.assertEqual(stage.sampler, {"temp": 0.7, "top_p": 0.95})
            stage.configure(0.0, 1.0)
            self.assertIsNone(stage.sampler)

    def test_persistent_session_detects_disconnection(self):
        a, b = self.pair()
        a.close()
        split.wait_idle(b)
        with self.assertRaises((ConnectionError, EOFError, ValueError, OSError)):
            split.recv(b)
        stage, tok = self.exchange(keep_loaded=True)
        self.assertEqual(tok.decoded, [[101, 102, 103]])

    def test_keep_loaded_checks_memory_even_when_idle(self):
        with patch.object(split.select, "select", return_value=([], [], [])), \
             patch.object(split, "check_ram", side_effect=MemoryError):
            with self.assertRaises(MemoryError):
                split.wait_idle(None)

    def test_smaller_blocks_after_threshold(self):
        self.assertEqual(split.block_size(131072-128), 128)
        self.assertEqual(split.block_size(131072), 64)
        stage, _ = self.exchange(prompt="x" * (131072+65-2), context=131072+68)
        self.assertEqual([(p, len(ids)) for p, ids in stage.requests[0][-5:]],
                         [(130944,128), (131072,64), (131136,1), (131137,1), (131138,1)])

    def test_capacity_exercises_storage_without_decoding_or_full_prefill(self):
        lengths = [4096, 16384, split.MAX_CONTEXT]
        stage, tok = self.exchange(capacity_test=lengths, context=max(lengths))
        self.assertEqual(stage.reserves, lengths)
        self.assertEqual(stage.gaps, [n-64 for n in lengths])
        self.assertEqual(stage.predictions, lengths)
        for n, request in zip(lengths, stage.requests, strict=True):
            self.assertEqual([(p, len(ids)) for p, ids in request], [(0, 128), (n-64, 64)])
        self.assertFalse(tok.decoded)
        self.assertIn("SYNTHETIC", self.log.getvalue().upper())
        self.assertNotIn("Answer", self.log.getvalue())

    def test_recall_prefills_every_position_and_resets_between_requests(self):
        lengths = [4096, 2049]
        stage, tok = self.exchange(recall=lengths, tokens=1)
        self.assertEqual(stage.predictions, lengths)
        self.assertEqual(len(tok.decoded), 2)
        self.assertFalse(stage.gaps)
        for n, request in zip(lengths, stage.requests, strict=True):
            ids = [v for _, block in request for v in block]
            self.assertEqual(request[0][0], 0)
            self.assertEqual(len(ids), n)
            self.assertIn("violet compass", "".join(map(chr, ids[:128])))
            self.assertIn("RECORDS_END", "".join(map(chr, ids[-128:])))

    def test_output_reservation_and_exact_boundaries(self):
        a = options(context=32768, tokens=2048)
        self.assertEqual(split.reserve_for(30720, a, False), 32768)
        self.assertEqual(split.reserve_for(32768, a, True), 32768)
        for n in (30721, 0, -1, 3.0, True, None):
            with self.subTest(n=n), self.assertRaises(ValueError):
                split.reserve_for(n, a, False)
        for n in (3840,4097,33024):
            with self.subTest(n=n), self.assertRaises(ValueError):
                split.reserve_for(n, a, True)
        self.assertEqual(len(split.encode(FakeTokenizer(), "x"*30718, 30720)), 30720)
        with self.assertRaises(ValueError):
            split.encode(FakeTokenizer(), "x"*30719, 30720)

    def test_invalid_token_ids(self):
        for ids in ([], [True], [-1], [262144], [1, "2"]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                split.encode(NS(apply_chat_template=lambda *a, **k: {"input_ids": ids}), "x", 8192)

    def test_false_start_replay_and_premature_end(self):
        for patch_header in ({"pos":128}, {"step":1}, {"last": True}, {"count": 127}, {"count":129}):
            with self.subTest(header=patch_header):
                a, b = self.pair()
                split.send(a, {**dict(pos=0,step=0,last=False,count=128), **patch_header})
                with self.assertRaises(ValueError):
                    split.serve(b, FakeStage(1), options(1), 129, False)
        a, b = self.pair()
        split.send(a, {"done":0})
        with self.assertRaises(ValueError):
            split.serve(b, FakeStage(1), options(1), 256, False)
        a, b = self.pair()
        stage = FakeStage(1)
        stage.reset(512)
        for _ in range(2):
            split.send(a, dict(pos=0,step=0,last=False,count=128), b"\0"*512)
        with patch.object(split,"unpack",unpack_ids), self.assertRaises(ValueError):
            split.serve(b,stage,options(1),256,False)
        self.assertEqual(stage.attention[0].offset,128)
        self.assertFalse(stage.predictions)

    def test_worker_rejects_length_overrun_and_synthetic_mismatch_before_reset(self):
        for args,n in ((options(1),8190), (options(1,capacity_test=[4096]), 8192)):
            a,b = self.pair()
            worker = FakeStage(1)
            split.send(a, {"request":0, "length":n})
            with self.assertRaises(ValueError):
                split.session(b, worker, None, args)
            self.assertEqual(worker.reserves, [])

    def test_controller_rejects_bad_acknowledgements(self):
        for reply, last in (({"next":4,"step":0},False), ({"next":3,"step":1},False),
                            ({"next":3,"step":0,"id":9},False),
                            ({"next":3,"step":0},True), ({"next":3,"step":0,"id":-1},True)):
            with self.subTest(reply=reply):
                a,b = self.pair()
                stage = FakeStage(0)
                stage.reset(512)
                split.send(b, reply)
                with patch.object(split,"pack",pack_ids), self.assertRaises(ValueError):
                    split.transfer(a,stage,[5,6,7],0,last,0)

    def test_indexer_and_kv_position_drift_and_gap_out_of_bounds(self):
        stage = FakeStage(0)
        stage.reset(4096)
        stage.advance(Tokens([7]*128),None)
        with self.assertRaises(ValueError):
            stage.synthetic_gap(4096)
        stage.attention[-1].offset -= 1
        with self.assertRaises(ValueError):
            stage.verify(128)

    def test_utf8_bom_multiline_file_and_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp)/"long prompt.txt"
            file.write_bytes(b"\xef\xbb\xbf  hello\r\n\xe2\x82\xac?\n ")
            self.assertEqual(split.read_prompt(file), "hello\n\u20ac?")
            stage, tok = self.exchange(file=file)
            self.assertEqual(stage.requests[0][0][1], [1]+tok.encode("hello\n\u20ac?")+[4])
            for bad in (b"", b"  \t", b"\xfe\xff", b"\xef\xbb\xbf"):
                file.write_bytes(bad)
                with self.assertRaises(ValueError):
                    split.read_prompt(file)
            with file.open("wb") as fd:
                fd.truncate(8*1024**2+1)
            for bad in (file, Path(temp), Path(temp)/"missing"):
                with self.assertRaises((OSError,ValueError)):
                    split.read_prompt(bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
