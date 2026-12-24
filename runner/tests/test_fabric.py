"""Offline fabric acceptance with NumPy storage and simulated MLX sends.

The wire protocol, port parser, environment setup, handshake, headers, data
validation and acknowledgements are real. There is no Metal or RDMA hardware
here. uint16 represents opaque BF16 words and does not model BF16 arithmetic.
Run with python -B -m unittest discover -s tests -p test_fabric.py -v.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from queue import Queue
import socket
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fabric
import split
import wire


def report(name="rdma_en2", state="PORT_ACTIVE (4)", addr="::ffff:169.254.12.34"):
    return f"""
hca_id: {name}
        transport: Thunderbolt (100)
        phys_port_cnt: 1
        port: 1
                state: {state}
                GID[  0]: fe80::cafe:1234:5678:9abc
                GID[  1]: {addr}
"""


class Discovery(unittest.TestCase):
    def test_select_only_active_thunderbolt_link(self):
        raw = (report("rdma_en3", "PORT_DOWN (1)") + report("other")
               + report("rdma_en8").replace("Thunderbolt", "Ethernet")
               + report("rdma_en12", addr="0000:0000:0000:0000:0000:ffff:a9fe:1234"))
        self.assertEqual(fabric.ports(raw), {"rdma_en12": ["169.254.18.52"]})
        self.assertEqual(fabric.choose(raw), "rdma_en12")
        self.assertEqual(fabric.ports(report()), {"rdma_en2": ["169.254.12.34"]})

    def test_ambiguous_or_unusable_links(self):
        two = report() + report("rdma_en6")
        self.assertEqual(fabric.choose(two, "rdma_en6"), "rdma_en6")
        for raw, requested in [
            ("", None), ("hca_id: ", None), (report(state="PORT_DOWN"), None),
            (report(addr="::ffff:169.254.4.9xyz"), None),
            (report(addr="fe80::1"), None), (report(addr="::ffff:0.0.0.0"), None),
            (report(addr="::ffff:999.999.999.999"), None), (two, None),
            (two, "rdma_en7"), (report() * 2, None),
        ]:
            with self.subTest(raw=raw, requested=requested), self.assertRaises(ValueError):
                fabric.choose(raw, requested)

    def test_discovery_runs_only_read_only_probe(self):
        with patch.object(fabric.sys, "platform", "darwin"), \
             patch.object(fabric.os.path, "isfile", return_value=True), \
             patch.dict(os.environ, NEMO_RDMA_DEVICE="rdma_en2"), \
             patch.object(fabric.subprocess, "check_output", return_value=report()) as run:
            self.assertEqual(fabric.discover(), "rdma_en2")
            run.assert_called_once_with(["/usr/bin/ibv_devinfo", "-v"], text=True, timeout=10)

    def test_deadline_preserves_existing_alarm_and_disarms_on_error(self):
        # Exercise the Darwin branch on any platform without scheduling an alarm.
        with patch.object(fabric.sys, "platform", "darwin"), \
             patch.object(fabric, "signal") as sig:
            sig.getsignal.return_value = sig.SIG_DFL
            sig.getitimer.return_value = (7., 0.)
            with self.assertRaises(ValueError), fabric._deadline(120):
                self.fail("Existing process alarm was replaced")
            sig.alarm.assert_not_called()
            sig.getitimer.return_value = (0., 0.)
            with self.assertRaisesRegex(RuntimeError, "raised inside"), fabric._deadline(45):
                raise RuntimeError("raised inside")
            self.assertEqual([c.args for c in sig.alarm.call_args_list], [(45,), (0,)])

    def test_environment_and_matrix_restored_on_exception(self):
        with patch.dict(os.environ, {"MLX_RANK": "9", "JACCL_RANK": "4",
                                    "JACCL_IBV_DEVICES": "old", "JACCL_RING": "1",
                                    "MLX_JACCL_COORDINATOR": "stale"}):
            original = dict(os.environ)
            with self.assertRaisesRegex(RuntimeError, "expected"), \
                 fabric.configuration(1, ["rdma_en2", "rdma_en4"]):
                self.assertEqual(os.environ["MLX_RANK"], "1")
                path = Path(os.environ["MLX_IBV_DEVICES"])
                self.assertEqual(json.loads(path.read_text()),
                                 [[None, "rdma_en2"], ["rdma_en4", None]])
                for k in ("JACCL_RANK", "JACCL_IBV_DEVICES", "JACCL_RING",
                          "MLX_JACCL_COORDINATOR", "MLX_JACCL_RING", "JACCL_COORDINATOR"):
                    self.assertNotIn(k, os.environ)
                raise RuntimeError("expected")
            self.assertEqual(dict(os.environ), original)
            self.assertFalse(path.exists())


class FakeGroup:
    def __init__(self, rank):
        self._rank = rank

    def rank(self):
        return self._rank

    def size(self):
        return 2


class FakeMLX:
    """A blocking receiver and an evaluated send, with one FIFO per rank."""
    bfloat16 = uint16 = np.dtype(np.uint16)
    float16, float32, int32 = np.dtype(np.float16), np.dtype(np.float32), np.dtype(np.int32)
    cpu = object()
    array = staticmethod(np.array)
    full = staticmethod(np.full)
    all = staticmethod(np.all)

    def __init__(self, rank, queues):
        self.distributed = self
        self.group = FakeGroup(rank)
        self.queues = queues
        self.pending = {}
        self.enabled = True
        self.gathered = []

    def is_available(self, backend):
        return backend == "jaccl" and self.enabled

    def init(self, *, strict, backend, all_gather_factory):
        rank = self.group.rank()
        if not strict or backend != "jaccl" or os.environ["MLX_RANK"] != str(rank):
            raise AssertionError("Expected strict JACCL and matching rank")
        devices = json.loads(Path(os.environ["MLX_IBV_DEVICES"]).read_text())
        if devices != [[None, "rdma_en2"], ["rdma_en5", None]]:
            raise AssertionError("Device matrix in wrong rank order")
        gather = all_gather_factory(rank, 2)
        self.gathered = [gather(bytes([rank + 1]) * n, n) for n in (4, 64, 4, 4)]
        return self.group

    def check(self, group, stream, peer):
        if group is not self.group or stream is not self.cpu or peer != 1 - group.rank():
            raise AssertionError("Wrong JACCL destination, group or stream")

    def send(self, x, dst, *, group, stream):
        self.check(group, stream, dst)
        self.pending[id(x)] = lambda: self.queues[dst].put(x.copy(), timeout=3)
        return x

    def recv(self, shape, dtype, src, *, group, stream):
        self.check(group, stream, src)
        x = np.empty(shape, dtype=dtype)

        def fill():
            data = self.queues[group.rank()].get(timeout=3)
            if data.dtype != x.dtype or data.shape != x.shape:
                raise AssertionError("Sender and receiver tensors disagree")
            x[...] = data

        self.pending[id(x)] = fill
        return x

    def eval(self, x):
        self.pending.pop(id(x))()


class Fabric(unittest.TestCase):
    def setUp(self):
        # Never arm an alarm during a simulated exchange, including on macOS.
        self.enterContext(patch.object(fabric, "_deadline", lambda _: nullcontext()))
        self.enterContext(redirect_stdout(StringIO()))
        self.pool = self.enterContext(ThreadPoolExecutor(max_workers=1))
        self.a, self.b = socket.socketpair()
        for sock in (self.a, self.b):
            self.enterContext(sock)
            sock.settimeout(3)
        self.queues = (Queue(), Queue())
        self.mx = [FakeMLX(i, self.queues) for i in (0, 1)]
        self.left, self.right = [fabric.Lane(x, x.group, i) for i, x in enumerate(self.mx)]

    def test_bootstrap_large_buffers_and_rank_order(self):
        # Exceed socket buffers to check opposite send/receive ordering.
        for sock in (self.a, self.b):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8192)
        left = fabric.Bootstrap(self.a, 0)
        right = fabric.Bootstrap(self.b, 1)
        for n in (4, 256 * 1024, 4):
            expected = b"A" * n + b"B" * n
            task = self.pool.submit(right.gather, b"B" * n, n)
            self.assertEqual(left.gather(b"A" * n, n), expected)
            self.assertEqual(task.result(5), expected)
        self.assertEqual((left.calls, right.calls), (3, 3))

    def test_reject_invalid_bootstrap(self):
        boot = fabric.Bootstrap(self.a, 0)
        for rank, size in [(1, 2), (0, 1), (0, 3)]:
            with self.assertRaises(ValueError):
                boot.factory(rank, size)
        for n in (-1, 2, True, wire.MAX_DATA + 1):
            with self.assertRaises(ValueError):
                boot.gather(b"x", n)
        for header, payload in [({"bootstrap": 2, "size": 1}, b"x"),
                                ({"bootstrap": 0, "size": 1}, b"")]:
            wire.send(self.b, header, payload)
            with self.assertRaises(ValueError):
                boot.gather(b"y", 1)
            self.assertEqual(wire.recv(self.b), ({"bootstrap": 0, "size": 1}, b"y"))
            self.assertEqual(boot.calls, 0)

    def test_initialize_with_other_rank_running_handshake_and_smoke(self):
        # Only one thread changes os.environ, as the real ranks are separate processes.
        def peer():
            self.assertEqual(fabric.exchange(self.b, 1, {"rank": 1, "device": "rdma_en5"}),
                             ({"rank": 0, "device": "rdma_en2"}, b""))
            gather = fabric.Bootstrap(self.b, 1).factory(1, 2)
            for n in (4, 64, 4, 4):
                self.assertEqual(gather(b"\x02" * n, n), b"\x01" * n + b"\x02" * n)
            self.right.smoke()

        job = self.pool.submit(peer)
        with patch.object(fabric, "discover", return_value="rdma_en2"), \
             fabric.active(self.a, "rdma", 0, self.mx[0]) as lane:
            job.result(5)
            self.assertIs(fabric.current(self.a), lane)
            self.assertEqual(self.mx[0].gathered, [b"\x01" * n + b"\x02" * n for n in (4,64,4,4)])
            self.assertEqual((lane.sent, lane.received, lane.frames), (0, 0, 0))
            fabric.send(self.a, {"done": 7})
            self.assertEqual(self.right.header(), {"done": 7})
            fabric.send(self.a, {"ready": True})
            self.assertEqual(wire.recv(self.b), ({"ready": True}, b""))
            with self.assertRaises(ValueError), fabric.active(self.a, "tcp", 0, self.mx[0]):
                self.fail("Duplicate active lane allowed")
        self.assertNotIn(self.a, fabric._ACTIVE)
        self.assertTrue(all(q.empty() for q in self.queues))
        self.assertFalse(any(x.pending for x in self.mx))

    def test_no_automatic_fallback_or_stale_group(self):
        mx = self.mx[0]
        mx.enabled = False
        with self.assertRaises(ValueError), fabric.active(self.a, "rdma", 0, mx):
            self.fail("Unexpected silent fallback")
        self.assertNotIn(self.a, fabric._ACTIVE)
        mx.enabled = True
        with patch.object(fabric, "discover", return_value="rdma_en2"):
            for remote, data in [({"rank": 0, "device": "rdma_en5"}, b""),
                                 ({"rank": True, "device": "rdma_en5"}, b""),
                                 ({"rank": 1, "device": "../en5"}, b""),
                                 ({"rank": 1, "device": "rdma_en5"}, b"extra")]:
                wire.send(self.b, remote, data)
                with self.assertRaises(ValueError):
                    fabric.initialize(self.a, 0, mx)
                wire.recv(self.b)
            wire.send(self.b, {"rank": 1, "device": "rdma_en5"})
            with patch.object(mx, "init", return_value=mx.group), self.assertRaises(ValueError):
                fabric.initialize(self.a, 0, mx)
            wire.recv(self.b)
        with fabric.active(self.a, "tcp", 0, mx) as lane:
            self.assertIsNone(lane)
            fabric.send(self.a, {"done": 7})
            self.assertEqual(wire.recv(self.b), ({"done": 7}, b""))

    def test_failed_challenge_stops_before_first_model_frame(self):
        self.left.ints(fabric.PROTOCOL + 1, 17)
        with self.assertRaisesRegex(ValueError, "challenge"):
            self.right.smoke()
        self.assertTrue(self.queues[0].empty())
        self.right.ints(0, fabric.PROTOCOL)
        with self.assertRaisesRegex(ValueError, "round trip"):
            self.left.smoke()
        self.assertEqual((self.left.frames, self.right.frames), (0, 0))

    def test_group_metadata_checked_after_handshake(self):
        mx = self.mx[0]

        def wrong_group(*, strict, backend, all_gather_factory):
            all_gather_factory(0, 2)(b"fake", 4)
            return FakeGroup(1)

        wire.send(self.b, {"rank": 1, "device": "rdma_en5"})
        wire.send(self.b, {"bootstrap": 0, "size": 4}, b"peer")
        with patch.object(fabric, "discover", return_value="rdma_en2"), \
             patch.object(mx, "init", side_effect=wrong_group), \
             self.assertRaisesRegex(ValueError, "wrong group"):
            fabric.initialize(self.a, 0, mx)
        self.assertEqual(wire.recv(self.b), ({"rank": 0, "device": "rdma_en2"}, b""))
        self.assertEqual(wire.recv(self.b), ({"bootstrap": 0, "size": 4}, b"fake"))
        self.assertTrue(all(q.empty() for q in self.queues))

    def test_frame_shapes_types_indices_accounting_and_finish(self):
        def worker(x, idx, pos, last, step):
            header = self.right.header()
            self.assertEqual((header["pos"], header["last"], header["step"]), (pos, last, step))
            value, shared = self.right.tensors(header)
            self.assertEqual(value.dtype, x.dtype)
            np.testing.assert_array_equal(value, x)
            if idx is not None:
                self.assertEqual(shared.dtype, np.int32)
                np.testing.assert_array_equal(shared, idx)
            else:
                self.assertIsNone(shared)
            reply = {"next": pos + x.shape[1], "step": step}
            if last:
                reply["id"] = 262143
            self.right.reply(reply)

        size = 0
        for dtype, n, pos, step, last, width in [
            (np.uint16, 128, 0, 0, False, 0),
            (np.float16, 128, 2048, 0, True, 2048),
            (np.float32, 1, 2176, 1, True, 2048),
        ]:
            x = (np.arange(n * 3 * 3072, dtype=np.int32) % 137).astype(dtype).reshape(1,n,3,3072)
            idx = (np.arange(n * width, dtype=np.int32) % (pos+n)).reshape(1,n,width) if width else None
            job = self.pool.submit(worker, x, idx, pos, last, step)
            token = self.left.forward(x, idx, pos, last, step)
            self.assertEqual(token, 262143 if last else None)
            job.result(5)
            size += 7 * 4 + x.nbytes + (idx.nbytes if width else 0)
        self.left.finish(2)
        self.assertEqual(self.right.header(), {"done": 2})
        self.assertEqual(self.left.sent, size + 7 * 4)
        self.assertEqual(self.left.sent, self.right.received)
        self.assertEqual(self.right.sent, 3 * 3 * 4)
        self.assertEqual(self.right.sent, self.left.received)
        self.assertEqual((self.left.frames, self.right.frames), (3, 3))
        self.assertTrue(all(q.empty() for q in self.queues))

    def test_reject_wrong_dtype_shape_and_width_before_transmit(self):
        x = np.zeros((1,1,3,3072), np.float16)
        for bad, idx in [(x.astype(np.float64), None), (x[:, :, :1], None),
                         (x, np.zeros((1,2,1))), (x, np.zeros((1,1,2))),
                         (x, np.empty((1,1,0)))]:
            with self.assertRaises(ValueError):
                self.left.forward(bad, idx, 0, True, 0)
        self.assertTrue(self.queues[1].empty())
        self.assertEqual(self.left.sent, 0)

    def test_invalid_index_contents(self):
        for bad in (-1, 31):
            self.left.ints(1, 30, 1, 1, 1, 0, 1)
            self.left._send(np.zeros((1,1,3,3072), np.uint16))
            self.left._send(np.full((1,1,1), bad, np.int32))
            with self.assertRaisesRegex(ValueError, "attention index"):
                self.right.tensors(self.right.header())

    def test_mismatched_ack_token_and_eos(self):
        x = np.zeros((1,1,3,3072), np.float16)
        for end, step, token, last in [(0, 1, 2, True), (1, 0, 2, True), (1, 1, -1, True),
                                       (1, 1, 262144, True), (1, 1, 2, False)]:
            self.right.ints(end, step, token)
            with self.assertRaises(ValueError):
                self.left.forward(x, None, 0, last, 1)
            self.right.tensors(self.right.header())
        for count in (0, True, 2049, -1):
            with self.assertRaises(ValueError):
                self.left.finish(count)
        self.assertEqual(self.left.frames, 0)

    def test_malformed_headers_and_finish(self):
        for i, value in [(0, 7), (1, -1), (1, 524288), (2, -1), (2, 2048), (3, 2), (4, 0), (4, 129),
                         (5, -1), (5, 3), (6, -1), (6, 2)]:
            header = [1, 0, 0, 1, 1, 0, 0]
            header[i] = value
            self.left.ints(*header)
            with self.subTest(header=header), self.assertRaises(ValueError):
                self.right.header()
        self.left.ints(1, 524287, 0, 1, 2, 0, 0)
        with self.assertRaises(ValueError):
            self.right.header()
        for values in [(2, 1, 1, 0, 0, 0, 0), (2, 0, 0, 0, 0, 0, 0), (2, 0, 2049, 0, 0, 0, 0)]:
            self.left.ints(*values)
            with self.assertRaises(ValueError):
                self.right.header()

    def test_tcp_pipeline(self):
        self._exercise_paths("pipeline")

    def test_real_split_drive_and_serve_tcp_vs_rdma(self):
        self._exercise_paths("serial")

    def _exercise_paths(self, prefill):
        # 17 prefill blocks cross the default 2048-token sparse index boundary.
        # Two more token steps yield the end-of-sequence reply. Actual split.py
        # dispatch, serializer, protocol and done acknowledgement run both ways.
        inputs = [i % 157 + 1 for i in range(2050)]
        replies = [79, 75, 2]
        args = SimpleNamespace(tokens=8, interactive=False, probe=False)
        self.enterContext(patch.object(split, "check_ram", lambda *a, **kw: None))
        self.enterContext(patch.object(split, "mx", self.mx[0], create=True))
        self.enterContext(patch.object(split, "np", np, create=True))
        self.enterContext(patch.object(fabric, "initialize",
                                       lambda sock, rank, mx: (self.left, self.right)[rank]))

        class Stage:
            cfg = SimpleNamespace(eos_token_id=2)

            def __init__(self, rank):
                self.rank = rank
                self.pos = 0
                self.history = []
                self.predictions = iter(replies)

            def embed(self, ids):
                return np.broadcast_to(np.array(ids, np.float16)[None, :, None, None],
                                       (1, len(ids), 3, 3072))

            def advance(self, x, shared):
                n = x.shape[1]
                self.pos += n
                indices = (np.broadcast_to(np.arange(2048, dtype=np.int32), (1, n, 2048))
                           if self.pos > 2048 else None)
                if self.rank:
                    if indices is not None:
                        np.testing.assert_array_equal(shared, indices)
                    elif shared is not None:
                        raise AssertionError("Indices arrived before initial cache filled")
                self.history.extend(x[0, :, 0, 0].astype(int).tolist())
                return x, indices

            def predict(self, x):
                return next(self.predictions)

            def verify(self, pos, report=False):
                if pos != self.pos:
                    raise AssertionError("Cache position mismatch")

        for mode in (("tcp", "rdma") if prefill == "serial" else ("tcp",)):
            decoded, control = [], []
            first, second = Stage(0), Stage(1)
            first.prefill = prefill

            def decode(ids, **kw):
                decoded.extend(ids)
                return "OK</s>"

            original = wire.send

            def record(sock, header, data=b""):
                control.append((dict(header), len(data)))
                original(sock, header, data)

            with self.subTest(mode=mode), patch.object(wire, "send", record), \
                 fabric.active(self.a, mode, 0, self.mx[0]), \
                 fabric.active(self.b, mode, 1, self.mx[1]):
                worker = self.pool.submit(split.serve, self.b, second, args, len(inputs), False)
                split.drive(self.a, first, SimpleNamespace(decode=decode), inputs, args,
                            len(inputs), False)
                worker.result(5)
                self.assertEqual(decoded, replies)
                self.assertEqual(first.history, inputs + replies[:-1])
                self.assertEqual(second.history, first.history)
                self.assertEqual(control[-1], ({"finished": 3}, 0))
                if mode == "rdma":
                    self.assertEqual(control, [({"finished": 3}, 0)])
                    self.assertEqual((self.left.frames, self.right.frames), (19, 19))
                    self.assertEqual(self.left.sent, self.right.received)
                    self.assertEqual(self.right.sent, self.left.received)
                    self.assertTrue(all(q.empty() for q in self.queues))
                else:
                    self.assertEqual(sum(bool(n) for _, n in control), 19)
                    self.assertEqual(control[-2], ({"done": 3}, 0))
                    self.assertEqual((self.left.frames, self.right.frames), (0, 0))

    def test_split_worker_rejects_bad_sequence_before_reading_tensor(self):
        self.left.ints(1, 0, 1, 1, 1, 0, 0)  # First prefill must use step 0.
        with patch.object(fabric, "initialize", return_value=self.right), \
             fabric.active(self.b, "rdma", 1, self.mx[1]), \
             self.assertRaisesRegex((ValueError, RuntimeError), "Invalid block sequence"):
            split.serve(self.b, None, SimpleNamespace(tokens=16), 1, False)
        self.assertNotIn(self.b, fabric._ACTIVE)
        self.assertTrue(all(q.empty() for q in self.queues))


if __name__ == "__main__":
    unittest.main()
