"""Synthetic log parser tests. No MLX or Mac is used."""
import json
import unittest

from compare_ssd import reference, comparison
from summarize import summary


class RecordedDataTests(unittest.TestCase):
    def test_csv_medians_and_counters(self):
        data = summary()
        garden, recall = data["garden"], data["recall"]
        self.assertEqual(garden["ssd"]["decode_tps"], 18.47767)
        self.assertEqual(garden["tcp"]["decode_tps"], 14.92)
        self.assertEqual(garden["rdma"]["decode_tps"], 26.60)
        self.assertEqual(round(garden["ssd"]["expert_fetched_B"]/1e9, 2), 109.55)
        self.assertEqual(round(garden["ssd"]["process_read_B"]/1e9, 2), 72.68)
        self.assertEqual(recall[8192]["pipeline"]["trials"], 2)
        self.assertAlmostEqual(recall[8192]["pipeline"]["ttft_s"], 13.00456)
        self.assertEqual(round(recall[8192]["wait_reduction_pct"], 1), 56.4)
        self.assertEqual(round(recall[2049]["wait_reduction_pct"], 1), 53.8)
        self.assertLess(recall[128]["wait_reduction_pct"], 0)
        self.assertNotIn("ssd", recall[129])


class SSDLogTests(unittest.TestCase):
    def setUp(self):
        self.ref = reference()
        self.log = ["oMLX 0.8.8 fraction 0.25 estimate 123 staging False",
                    "Offloaded layers 28 MLX bytes 123 load s 1.2"]
        self.rows = [dict(trial=i-1, n=(29, 28, 42)[min(i, 2)], tokens=128,
                          peak_B=900, process_read_B=0, misses=2, hits=3, fetched_bytes=123,
                          ttft_s=i+1, decode_tps=i+2, input_sha256=self.ref["input_sha256"],
                          output_sha256=self.ref["pairs"][0]["output_sha256"]) for i in range(7)]
        self.totals = dict(layers=28, misses=14, hits=21, fetched_bytes=861)

    def make_log(self):
        return "\n".join(self.log + [json.dumps(row) for row in self.rows] +
                         ["Complete " + str(self.totals)])

    def test_warmups_excluded_and_cache_hits_distinct_from_disk_reads(self):
        results = comparison(self.make_log(), self.ref)
        self.assertEqual(results["ssd"]["median_decode_tps"], 6)
        self.assertEqual(results["ssd"]["median_ttft_s"], 5)
        self.assertEqual(results["ssd"]["process_read_B"], 0)
        self.assertEqual(results["ssd"]["logical_expert_fetch_B"], 615)
        self.assertEqual(results["rdma"]["median_decode_tps"], self.ref["rdma"]["median_decode_tps"])

    def test_different_outputs_suppress_matched_speed_claim(self):
        self.rows[2]["output_sha256"] = "b"*64
        results = comparison(self.make_log(), self.ref)
        self.assertEqual(results["same_output_tokens_per_trial"], [False, True, True, True, True])
        self.assertNotIn("decode_tps_divided_by_ssd", results["tcp"])
        self.assertIn("warning", results)

    def test_incomplete_runs_rejected(self):
        with self.assertRaises(ValueError):
            comparison(self.make_log().split("Complete ")[0], self.ref)
        self.rows.pop()
        with self.assertRaises(ValueError):
            comparison(self.make_log(), self.ref)

    def test_invalid_trial_data_rejected(self):
        for k, v in [("trial", 0), ("n", 43), ("tokens", 127), ("input_sha256", "b"*64),
                     ("ttft_s", float("nan")), ("decode_tps", True), ("hits", -1),
                     ("fetched_bytes", 0), ("misses", 3)]:
            with self.subTest(k=k):
                original, self.rows[2][k] = self.rows[2][k], v
                with self.assertRaises(ValueError):
                    comparison(self.make_log(), self.ref)
                self.rows[2][k] = original

    def test_no_actual_fetches_rejected(self):
        for row in [*self.rows, self.totals]:
            row.update(misses=0, fetched_bytes=0)
        with self.assertRaises(ValueError):
            comparison(self.make_log(), self.ref)


if __name__ == "__main__":
    unittest.main()
