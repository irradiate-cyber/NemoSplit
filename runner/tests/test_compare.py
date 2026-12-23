"""Offline fixtures. None of these synthetic timing rows describe actual hardware."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import compare


class CompareTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(temp.cleanup)
        self.tcp = Path(temp.name) / "tcp.jsonl"
        self.rdma = Path(temp.name) / "rdma.jsonl"
        self.rows = [
            {"transport": "tcp", "backend": "tcp", "pair_id": "example",
             "model": "mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp",
             "layout": "a"*64, "runner_sha256": "b"*64, "input_sha256": "f"*64,
             "macos":"27.3.1","python":"3.13.18",
             "versions": ["0.8.8", "0.32.5", "0.32.2", "0.8.6"],
             "context": 32768, "cap": 128, "trial": n,
             "prompt_sha256": "1d9a5f4cda2d88ea135ef0bf8fd95d87be03a69b9f44c1b8d14792b259434ee4",
             "input_tokens": 42, "output_tokens": 128, "output_sha256": "c"*64,
             "ttft_s": t, "decode_tps": r, "swapouts_delta": 0,
             "rdma_bytes": 0, "pressure_ok": True, "extra": {"ignored": 1}}
            for n, (t, r) in enumerate(zip([.5, .3, .4, .6, .2], [20, 21, 18, 19, 25]), 1)]
        self.other = [dict(row, transport="rdma", backend="jaccl", rdma_bytes=24000,
                           ttft_s=row["ttft_s"] * .75, decode_tps=row["decode_tps"] * 1.10)
                      for row in self.rows][::-1]
        self.write(self.tcp, self.rows)
        self.write(self.rdma, self.other)

    def write(self, path, rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def test_matched_pair_and_historical_reference(self):
        r = compare.compare(self.tcp, self.rdma)
        self.assertEqual(r["tcp"]["median_decode_tps"], 20)
        self.assertAlmostEqual(r["rdma"]["median_ttft_s"], .3)
        self.assertEqual(r["rdma"]["rdma_bytes_total"], 120000)
        self.assertAlmostEqual(r["rdma_vs_tcp"]["decode_change_pct"], 10)
        self.assertAlmostEqual(r["rdma_vs_tcp"]["ttft_change_pct"], -25)
        self.assertEqual(r["tcp"]["range_decode_tps"], [18,25])
        self.assertEqual([p["trial"] for p in r["pairs"]], [1,2,3,4,5])
        self.assertEqual(r["pairs"][0]["rdma_decode_tps"],22)
        text = compare.markdown(r)
        for value in ("+10.00%", "-25.00%", "17.04", "0.210"):
            self.assertIn(value, text)

    def test_cli_json_and_reversed_files(self):
        result = subprocess.run([sys.executable, "-B", str(Path(compare.__file__).resolve()),
                                 str(self.tcp), str(self.rdma), "--json"],
                                capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout), compare.compare(self.tcp, self.rdma))
        out, error = StringIO(), StringIO()
        with redirect_stderr(error), redirect_stdout(out):
            rc = compare.main([str(self.rdma), str(self.tcp)])
        self.assertEqual(rc, 2)
        self.assertFalse(out.getvalue())
        self.assertIn("rejected", error.getvalue())

    def test_ineligible_and_mismatched_records(self):
        for key, bad in [
            ("transport","tcp"), ("backend","tcp"), ("pair_id","different session"),
            ("model","other"), ("layout","0"*64), ("versions",["X"]*4), ("versions",["X"]),
            ("context",16384), ("cap",256), ("trial",True), ("trial",8),
            ("prompt_sha256","a"*64), ("input_tokens",41), ("output_tokens",127),
            ("output_sha256","d"*64), ("output_sha256","short"), ("ttft_s",0.0),
            ("ttft_s",float("inf")), ("decode_tps",float("nan")), ("decode_tps",False),
            ("decode_tps",-1), ("swapouts_delta",3), ("swapouts_delta",False),
            ("pressure_ok",False), ("pressure_ok",1), ("rdma_bytes",0),
            ("rdma_bytes",True), ("runner_sha256","e"*64), ("ok",False), ("warmup",True),
        ]:
            with self.subTest(field=key, value=bad):
                self.write(self.rdma, [dict(self.other[0], **{key:bad}), *self.other[1:]])
                with self.assertRaises(ValueError):
                    compare.compare(self.tcp,self.rdma)

    def test_wrong_prompt_in_both_files(self):
        for path, rows in [(self.tcp,self.rows), (self.rdma,self.other)]:
            self.write(path,[dict(row,prompt_sha256="d"*64) for row in rows])
        with self.assertRaisesRegex(ValueError, "prompt_sha256"):
            compare.compare(self.tcp,self.rdma)

    def test_tcp_rdma_leak_and_missing_fields(self):
        self.write(self.tcp,[dict(self.rows[0],rdma_bytes=1),*self.rows[1:]])
        with self.assertRaisesRegex(ValueError, "rdma_bytes"):
            compare.compare(self.tcp,self.rdma)
        for key in set(self.rows[0]) - {"extra"}:
            with self.subTest(field=key):
                bad = self.rows[0].copy()
                del bad[key]
                self.write(self.tcp,[bad,*self.rows[1:]])
                with self.assertRaises(ValueError):
                    compare.compare(self.tcp,self.rdma)

    def test_duplicate_or_missing_trials(self):
        for bad in [[], self.rows[1:], self.rows+[self.rows[0]],
                    [self.rows[1]]+self.rows[1:]]:
            self.write(self.tcp,bad)
            with self.assertRaises(ValueError):
                compare.compare(self.tcp,self.rdma)

    def test_malformed_or_duplicate_json(self):
        for bad in ["[]", '{"backend":1,"backend":2}', "null", "\n", '{"runner":']:
            self.tcp.write_text(bad,encoding="utf8")
            with self.assertRaisesRegex(ValueError, "line 1"):
                compare.compare(self.tcp,self.rdma)

    def test_negative_performance_keeps_correct_signs(self):
        self.write(self.rdma,[dict(row,ttft_s=row["ttft_s"]*2, decode_tps=row["decode_tps"]*.5)
                              for row in self.other])
        change = compare.compare(self.tcp,self.rdma)["rdma_vs_tcp"]
        self.assertAlmostEqual(change["decode_change_pct"], -45)
        self.assertAlmostEqual(change["ttft_change_pct"], 50)


if __name__ == "__main__":
    unittest.main()
