"""Offline, synthetic controller logs. No model, network or Mac required."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import compare_nano as nano


def trials(mode):
    rows = []
    for i in range(1, 6):
        row = dict(trial=i, n=42, tokens=128, input_sha256="a"*64, output_sha256=str(i)*64,
                   ttft_s=i / (2 if mode == "jaccl" else 1), decode_tps=i * (4 if mode == "jaccl" else 2),
                   process_read_B=i, peak_B=100)
        if mode == "ssd":
            row.update(hits=2, misses=1, fetched_bytes=1000)
        else:
            row.update(backend=mode, rank=0, pressure=1, peer_pressure=1, swapouts=0,
                       peer_swapouts=0, peer_read_B=10*i, peer_peak_B=200)
        rows.append(row)
    return rows


class Compare(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ring = self.log("ring", trials("ring"))
        self.jaccl = self.log("jaccl", trials("jaccl"))

    def log(self, name, rows):
        path = self.root / name
        noise = 'Setup\n{"rank":0}\n{"trial":-1}\n{"trial":0,"process_read_B":900}\n'
        path.write_text(noise + "\nstatus\n".join(map(json.dumps, rows)), encoding="utf8")
        return path

    def test_cli_matched_and_historical(self):
        raw = subprocess.check_output([sys.executable, "-B", nano.__file__, self.ring, self.jaccl],
                                      cwd=self.root, text=True)
        result = json.loads(raw)
        self.assertEqual(result["jaccl_vs_ring"], dict(decode_speedup=2, decode_gain_pct=100, ttft_reduction_pct=50))
        self.assertEqual(result["ring"]["total_process_read_B"], 165)
        self.assertEqual(result["jaccl"]["median_decode_tps"], 12)
        self.assertEqual(result["historical_ssd"]["total_process_read_B"], 72_682_102_784)
        self.assertEqual(result["historical_ssd"]["median_ttft_s"], 1.3089)

    def test_digest_mismatch_retains_profiles_only(self):
        for key in ("input_sha256", "output_sha256"):
            rows = trials("jaccl")
            rows[3][key] = "f"*64
            self.log("jaccl", rows)
            report = nano.compare(self.ring, self.jaccl)
            self.assertIn("warning", report)
            self.assertNotIn("jaccl_vs_ring", report)
            self.assertEqual(report["mismatched_trials"][key], [4])
            self.assertEqual(report["ring"]["trials"], 5)

    def test_invalid_trials(self):
        rows = trials("ring")
        for bad in (rows[:4], rows + rows[-1:], rows[1:] + rows[:1], [rows[0]]*5):
            self.log("ring", bad)
            with self.assertRaises(ValueError):
                nano.compare(self.ring, self.jaccl)

    def test_invalid_controller_samples(self):
        for key, value in dict(rank=1, backend="jaccl", n=41, tokens=127, process_read_B=-1,
                               peer_read_B=False, peak_B=0, peer_peak_B=-1, swapouts=1,
                               peer_swapouts=True, pressure=2, peer_pressure=2, ttft_s=0,
                               decode_tps=float("inf"), input_sha256="x"*64, output_sha256=None).items():
            with self.subTest(field=key):
                rows = trials("ring")
                rows[1][key] = value
                self.log("ring", rows)
                with self.assertRaises(ValueError):
                    nano.compare(self.ring, self.jaccl)

    def test_fresh_ssd_is_separate(self):
        rows = trials("ssd")
        rows[0]["output_sha256"] = "b"*64
        path = self.log("ssd", rows)
        report = nano.compare(self.ring, self.jaccl, path)
        self.assertEqual(report["ssd"]["total_process_read_B"], 15)
        self.assertEqual(report["ssd"]["logical_expert_fetch_B"], 5000)
        self.assertEqual(report["ssd"]["matching_ring_outputs"], 4)
        self.assertEqual(report["jaccl_vs_ring"]["decode_speedup"], 2)
        with self.assertRaises(ValueError):
            nano.compare(self.ring, self.jaccl, self.ring)
        self.log("ssd", rows[:-1])
        with self.assertRaises(ValueError):
            nano.compare(self.ring, self.jaccl, path)
        rows[2]["input_sha256"] = "b"*64
        self.log("ssd", rows)
        with self.assertRaisesRegex(ValueError, "prompt hashes differ"):
            nano.compare(self.ring, self.jaccl, path)


if __name__ == "__main__":
    unittest.main()
