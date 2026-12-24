"""In-memory smoke checks for compare_long.py. All timing data are synthetic."""
import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import unittest
from unittest.mock import patch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_long as c


class Archive(unittest.TestCase):
    def test_original_csv(self):
        data = Path(__file__).resolve().parents[2] / "benchmarks/data"
        out = io.StringIO()
        with redirect_stdout(out):
            c.main([str(data)])
        self.assertEqual(out.getvalue(), (data/"long20a.csv").read_text(encoding="utf-8-sig"))


class Logs(unittest.TestCase):
    def setUp(self):
        self.logs = {}
        for mode in ("tcp", "rdma"):
            for rank in (0, 1):
                rows = self.logs[f"long20a-{mode}-rank{rank}.jsonl"] = []
                for i, length in enumerate(c.LENGTHS):
                    frames = length//128 + 31 if mode == "rdma" else 0
                    tx = 28*(frames+1)+(length+31)*18432 if frames else 0
                    rx = 12*frames
                    row = dict(rank=rank,mode=mode,runner=c.RUNNER,layout="b"*64,
                               versions=["1","2","3","4"], macos="27.3.1", length=length,
                               cap=96,window=67584,frames=frames,tx=rx if rank else tx,
                               rx=tx if rank else rx,read=2,pageins=1,peak=27000000000,
                               swapouts=0,pressure=1)
                    if not rank:
                        row.update(ttft=8 if frames else 10,tps=18 if frames else 12,
                                   generated=32,answer="violet compass",
                                   insha=str(i)*64,outsha="e"*64)
                    rows.append(row)
        def read(path, **_):
            return io.StringIO("".join(json.dumps(r)+"\n" for r in self.logs[path.name]))
        mock = patch.object(Path, "open", read)
        mock.start()
        self.addCleanup(mock.stop)

    def test_csv(self):
        out = io.StringIO()
        with redirect_stdout(out):
            c.main(["."])
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual([int(r["input_tokens"]) for r in rows],list(c.LENGTHS[1:]))
        self.assertEqual(float(rows[0]["ttft_change_pct"]),-20)
        self.assertEqual(float(rows[0]["decode_tps_change_pct"]),50)
        self.assertEqual(int(rows[-1]["rdma_frames"]),543)
        self.assertEqual(rows[0]["rdma_recall"],"pass")

    def test_tcp_only(self):
        self.logs = {k:r for k,r in self.logs.items() if "tcp" in k}
        rows = c.collect(".",tcp_only=True)
        self.assertEqual(len(rows),4)
        self.assertFalse(any("rdma" in k for k in rows[0]))

    def test_previous_runner_logs(self):
        for rows in self.logs.values():
            for row in rows:
                row["runner"] = c.PREVIOUS_RUNNER
        self.assertEqual(len(c.collect(".")), 4)
        for row in self.logs["long20a-rdma-rank1.jsonl"]:
            row["runner"] = c.RUNNER
        with self.assertRaisesRegex(ValueError, "mismatched runner"):
            c.collect(".")

    def test_mixed_runs(self):
        tcp = self.logs["long20a-tcp-rank0.jsonl"]
        tcp[0]["runner"] = c.ARCHIVED_RUNNER
        with self.assertRaisesRegex(ValueError, "mismatched runner"):
            c.collect(".")
        for row in tcp:
            row["runner"] = c.ARCHIVED_RUNNER
        with self.assertRaisesRegex(ValueError, "mismatched runner"):
            c.collect(".", tcp_only=True)
        for row in self.logs["long20a-tcp-rank1.jsonl"]:
            row["runner"] = c.ARCHIVED_RUNNER
        self.assertEqual(len(c.collect(".", tcp_only=True)), 4)
        with self.assertRaisesRegex(ValueError, "mismatched runner"):
            c.collect(".")

    def test_errors(self):
        for rank,k,bad in [(1,"frames",0),(0,"tx",123),(1,"rx",0),(0,"swapouts",1),
                          (1,"pressure",2),(0,"rank",1),(1,"length",42),(0,"runner","f"*64),
                          (1,"layout","a"*64),(0,"outsha","a"*64),(0,"insha","f"*64),
                          (0,"ttft",float("nan")),(0,"peak",0),(1,"pageins",-1)]:
            row = self.logs[f"long20a-rdma-rank{rank}.jsonl"][0]
            with self.subTest(k=k), patch.dict(row,{k:bad}), self.assertRaises(ValueError):
                c.collect(".")
        self.logs["long20a-tcp-rank0.jsonl"].pop()
        with self.assertRaises(ValueError):
            c.collect(".")


if __name__ == "__main__":
    unittest.main()
