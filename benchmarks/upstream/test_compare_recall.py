"""Offline tests with synthetic rank-zero logs. No MLX or network required."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import compare_recall as recall


def records(backend):
    yield dict(rank=0, omlx="0.8.9", mlx="0.32.5", lm="0.32.2", vlm="0.8.6")
    yield dict(rank=0, backend=backend, strict=True, gathered=[0, 1], bf16=True)
    yield dict(rank=0, cache_entries=20, weights=27_496_588_740)
    for n, prompt in recall.PROMPTS.items():
        yield dict(rank=0, backend=backend, n=n, tokens=33, eos=True,
                   answer="Violet Compass", correct=True, offsets=[n+32]*8, peer_offset_ok=1,
                   ttft_s=n/(128 if backend == "ring" else 256),
                   decode_tps=20 if backend == "ring" else 25, input_sha256=prompt,
                   output_sha256="a"*64, process_read_B=1, peer_read_B=1,
                   peak_B=30_000_000_000 if n == 512 else 28_500_000_000,
                   peer_peak_B=28_400_000_000, swapouts=0, peer_swapouts=0,
                   pressure=1, peer_pressure=1)


class CompareRecall(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ring = self.log("ring")
        self.jaccl = self.log("jaccl")

    def log(self, backend, rows=None, complete=True):
        path = self.root / backend
        text = "Starting\n" + "\nPrefill progress\n".join(map(json.dumps, records(backend) if rows is None else rows))
        if complete:
            text += f"\nDONE {backend} rank 0 all five lengths\n"
        path.write_text(text, encoding="utf-8-sig")
        return path

    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-B", recall.__file__, self.ring, self.jaccl, *args],
                              cwd=self.root, text=True, capture_output=True)

    def test_table_and_csv(self):
        cli = self.run_cli()
        self.assertEqual(cli.returncode, 0, cli.stderr)
        lines = cli.stdout.splitlines()
        self.assertLessEqual(len(lines), 16)
        self.assertLessEqual(max(map(len, lines)), 76)
        self.assertEqual(cli.stdout.count("yes/yes"), 4)
        self.assertIn("28.500/28.400", cli.stdout)
        self.assertIn("Process reads 8 B", cli.stdout)
        cli = self.run_cli("--csv")
        self.assertEqual(cli.returncode, 0, cli.stderr)
        rows = list(csv.DictReader(cli.stdout.splitlines()))
        self.assertEqual([int(r["input_tokens"]) for r in rows], [8192, 16384, 32768, 65536])
        self.assertEqual(float(rows[0]["ttft_change_pct"]), -50)
        self.assertEqual(float(rows[0]["decode_change_pct"]), 25)
        self.assertEqual(float(rows[0]["rdma_prompt_tps"]), 256)

    def test_different_answers_suppress_speed_comparison(self):
        rows = list(records("jaccl"))
        rows[-1].update(answer="wrong", correct=False, output_sha256="b"*64)
        self.log("jaccl", rows)
        last = recall.compare(self.ring, self.jaccl)[-1]
        self.assertFalse(last["output_hash_match"])
        self.assertFalse(last["rdma_correct"])
        self.assertIsNone(last["decode_change_pct"])
        self.assertIsNone(last["ttft_change_pct"])
        self.assertIn("yes/no", self.run_cli().stdout)

    def test_guard_and_fidelity_failures(self):
        for key, bad in dict(rank=1, backend="jaccl", n=512, tokens=True, eos=False,
                             offsets=[65536], peer_offset_ok=0, answer="wrong", correct=1,
                             ttft_s=0, decode_tps=float("nan"), input_sha256="0"*64,
                             output_sha256="bad", swapouts=1, peer_swapouts=True, pressure=2,
                             peer_pressure=0, peak_B=0, peer_peak_B=-1, peer_read_B=-1).items():
            with self.subTest(field=key):
                rows = list(records("ring"))
                rows[-1][key] = bad
                self.log("ring", rows)
                with self.assertRaisesRegex(ValueError, "ring:"):
                    recall.compare(self.ring, self.jaccl)

    def test_incomplete_repeated_failed_or_mixed_runs(self):
        rows = list(records("ring"))
        for invalid in (rows[:-1], rows + rows[-1:], rows[1:], rows[:1] + rows[2:],
                        rows[:3] + rows[4:], rows + [{"stop": True}]):
            self.log("ring", invalid)
            with self.assertRaises(ValueError):
                recall.compare(self.ring, self.jaccl)
        rows[0]["mlx"] = "other"
        self.log("ring", rows)
        with self.assertRaisesRegex(ValueError, "versions differ"):
            recall.compare(self.ring, self.jaccl)
        self.log("ring", complete=False)
        cli = self.run_cli()
        self.assertEqual(cli.returncode, 2)
        self.assertIn("incomplete ring run", cli.stderr)
        self.assertNotIn("Traceback", cli.stderr)


if __name__ == "__main__":
    unittest.main()
