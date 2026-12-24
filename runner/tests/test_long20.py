"""Offline long-run launch checks with simulated model stages and counters."""
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import compare_long as c
import fabric
import launch
import long20
import split


class LongBenchmark(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())) / "results"
        self.enterContext(patch.object(long20, "RESULTS", self.folder))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))

    def test_launch(self):
        self.enterContext(patch.object(sys, "platform", "darwin"))
        self.enterContext(patch.object(launch.os, "umask"))
        self.enterContext(patch.object(launch, "python_path", return_value="venv/python"))
        self.enterContext(patch.object(launch, "get_local", return_value="local"))
        bridge = self.enterContext(patch.object(launch.wire, "_bridge_index"))
        discover = self.enterContext(patch.object(fabric, "discover"))
        execute = self.enterContext(patch.object(launch.os, "execve"))
        for rank, mode in (("0", "tcp"), ("1", "rdma")):
            with patch.object(sys, "argv", ["launch.py", "long", rank, "peer", mode, "Tag1"]):
                launch.main()
            bridge.assert_called_with(int(rank), "local", "peer")
            python, cmd, env = execute.call_args.args
            self.assertEqual(cmd, [python, "-Bsu", str(HERE/"long20.py"), rank, mode,
                                   "Tag1", "local", "peer"])
            self.assertEqual(env["NEMO_TRANSPORT"], mode)
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        discover.assert_called_once()
        for extra in ([], ["../x"], ["Tag1", "--prefill", "pipeline"]):
            argv = ["launch.py", "long", "1", "peer", "tcp", *extra]
            with patch.object(sys, "argv", argv), self.assertRaises(SystemExit):
                launch.main()
        self.assertEqual(bridge.call_count, 2)
        self.assertEqual(execute.call_count, 2)

    def test_preflight(self):
        self.assertEqual(fabric.source_hash(), c.RUNNER)
        for tag in ("", "x"*49, "a.b", "ß", "abc\n", "../test", "/test", "a_b"):
            with self.subTest(tag=tag), self.assertRaisesRegex(ValueError, "tag"):
                long20.preflight(1, "tcp", tag)
        with patch.object(fabric, "source_hash", return_value=c.ARCHIVED_RUNNER):
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                long20.preflight(1, "tcp", "Tag1")
        self.assertFalse(self.folder.exists())
        self.folder.mkdir()
        saved = self.folder/"Tag1-tcp-rank1.jsonl"
        saved.write_text("keep me")
        with self.assertRaisesRegex(ValueError, "already exists"):
            long20.preflight(1, "tcp", "Tag1")
        self.assertEqual(saved.read_text(), "keep me")
        long20.preflight(0, "tcp", "Tag1")
        long20.preflight(1, "rdma", "Tag1")

    def test_optimized_python_refused(self):
        for script, argv in (("launch.py", ["long", "0", "peer", "tcp", "../bad"]),
                             ("long20.py", ["0", "tcp", "../bad", "local", "peer"])):
            proc = subprocess.run([sys.executable, "-B", "-O", str(HERE/script), *argv],
                                  capture_output=True, text=True, timeout=10)
            self.assertEqual(proc.returncode, 2)
            self.assertIn("without -O", proc.stderr)

    def test_round_trip(self):
        self.enterContext(patch.object(long20.platform, "mac_ver", return_value=("27.3.1",)))
        mx = Mock()
        mx.get_peak_memory.return_value = 27_000_000_000
        self.enterContext(patch.multiple(
            split, create=True, mx=mx, original_outs=1, memory=lambda: (0, 1, 0, 1),
            check_ram=Mock(), io_totals=lambda: (0, 0, 0), match=Mock(),
            recall_ids=lambda tok, length: [3]*length,
            drive=Mock(return_value=([4, 5], "violet compass", 1, 0.25)), serve=Mock()))

        def fake_main(on_ready, argv):
            rank = int(argv[0])
            self.assertEqual(argv[1:], ["local", "peer", "--run", "--context", "67584",
                             "--tokens", "96", "--transport", "tcp", "--prefill", "serial",
                             "--recall", "512,8192,16384,32768,65536"])
            args = NS(rank=rank, transport="tcp", tokens=96, context=67584, runner=c.RUNNER,
                      digest="d"*64, versions=["1", "2", "3", "4"])
            on_ready(object(), Mock(), None, args)

        with patch.object(split, "main", fake_main):
            for rank in ("1", "0"):
                long20.main([rank, "tcp", "Tag1", "local", "peer"])
        self.assertEqual(split.serve.call_count, 5)
        self.assertEqual(split.drive.call_count, 5)
        rows = c.collect(self.folder, "Tag1", tcp_only=True)
        self.assertEqual([row["input_tokens"] for row in rows], list(c.LENGTHS[1:]))
        self.assertTrue(all(row["tcp_decode_tps"] == "4.0000" for row in rows))


if __name__ == "__main__":
    unittest.main()
