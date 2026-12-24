"""Run with python -B tests/test_weights.py. No real model files required."""

from pathlib import Path
import json
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weights import Plan


PREFIX = "language_model.model."
HEAD = "language_model.lm_head.weight"
EMBED = PREFIX + "embed_tokens.weight"
S1, S2 = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"


def make_fixture(root, mutate=None):
    config = {"model_type": "mistral_large5", "text_config": {"num_hidden_layers": 40}}
    groups = {
        S1: {EMBED: "BF16", "vision_tower.a": "F32", "language_model.mtp.b": "F16"},
        S2: {HEAD: "U32", PREFIX + "norm.weight": "BF16",
             PREFIX + "wide_residual_readout.read_logit": "F32",
             "multi_modal_projector.bias": "U8"},
    }
    for i in range(40):
        prefix = f"{PREFIX}layers.{i}."
        groups[S1 if i % 2 else S2][prefix + "attn.weight"] = "U32"
        groups[S2 if i % 2 else S1][prefix + "attn.scales"] = "U8"
        groups[S2][prefix + "attn.qscale_act"] = "BF16"
        groups[S1][prefix + "attn.qscale_weight"] = "F32"
    idx = {"metadata": {"total_size": 0}, "weight_map": {}}
    headers, payloads = {}, {}
    for name, group in groups.items():
        headers[name] = {"__metadata__": {"format": "mlx"}}
        payload = bytearray()
        for key, dtype in group.items():
            size = {"BF16": 2, "F32": 4, "F16": 2, "U32": 4, "U8": 1}[dtype]
            headers[name][key] = {"shape": [1], "dtype": dtype,
                                  "data_offsets": [len(payload), len(payload) + size]}
            payload.extend(b"x" * size)
            idx["weight_map"][key] = name
        payloads[name] = payload
        idx["metadata"]["total_size"] += len(payload)
    if mutate:
        mutate(idx, headers, payloads)
    for name, header in headers.items():
        data = json.dumps(header).encode("utf8")
        data += b" " * ((-len(data)) % 8)
        (root / name).write_bytes(struct.pack("<Q", len(data)) + data + payloads[name])
    (root / "config.json").write_text(json.dumps(config), encoding="utf8")
    (root / "model.safetensors.index.json").write_text(json.dumps(idx), encoding="utf8")
    return headers


class TestPlan(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.headers = make_fixture(self.root)

    def test_complete_disjoint_text_partition(self):
        a, b = (Plan(self.root, i) for i in (0, 1))
        self.assertEqual(a.nbytes, 102)
        self.assertEqual(b.nbytes, 110)
        self.assertEqual(a.total_bytes, b.total_bytes)
        self.assertEqual(a.total_bytes, 212)
        self.assertEqual(a.full_bytes, 459)
        self.assertEqual(a.digest, b.digest)
        self.assertEqual(len(a.digest), 64)
        self.assertTrue(set(a.keys).isdisjoint(b.keys))
        self.assertIn(EMBED, a.keys)
        self.assertIn(HEAD, b.keys)
        self.assertIn(PREFIX + "layers.19.attn.weight", a.keys)
        self.assertIn(PREFIX + "layers.20.attn.weight", b.keys)
        self.assertFalse(any("qscale" in key or "vision" in key or "mtp" in key or
                             "projector" in key for key in (*a.keys, *b.keys)))
        with self.assertRaises(ValueError):
            a.load(PREFIX + "layers.20.")
        with self.assertRaises(ValueError):
            b.load("language_model.lm_head")
        with self.assertRaises(ValueError):
            Plan(self.root, -1)

    def test_boundaries_partition_exactly_once(self):
        expected = set(Plan(self.root, 0).keys) | set(Plan(self.root, 1).keys)
        for cut in range(18, 23):
            a, b = [Plan(self.root, rank, cut) for rank in (0, 1)]
            self.assertEqual([*a.indices, *b.indices], list(range(40)))
            self.assertTrue(set(a.keys).isdisjoint(b.keys))
            self.assertEqual(set(a.keys) | set(b.keys), expected)
            self.assertEqual(a.nbytes + b.nbytes, a.total_bytes)
            self.assertIn(PREFIX + f"layers.{cut-1}.attn.weight", a.keys)
            self.assertIn(PREFIX + f"layers.{cut}.attn.weight", b.keys)
        for cut in (None, False, 17, 23, 20.0, "20"):
            with self.assertRaises(ValueError):
                Plan(self.root, 0, cut)

    def test_index_size_conventions(self):
        payload_bytes = 459
        disk_bytes = sum((self.root / name).stat().st_size for name in (S1, S2))
        self.assertGreater(disk_bytes, payload_bytes)
        path = self.root / "model.safetensors.index.json"
        idx = json.loads(path.read_text())
        for size in (payload_bytes, disk_bytes):
            idx["metadata"]["total_size"] = size
            path.write_text(json.dumps(idx))
            self.assertEqual(Plan(self.root, 0).full_bytes, payload_bytes)
            self.assertEqual(Plan(self.root, 1).total_bytes, 212)
        for size in (payload_bytes - 1, payload_bytes + 1, disk_bytes - 1, disk_bytes + 1):
            idx["metadata"]["total_size"] = size
            path.write_text(json.dumps(idx))
            with self.assertRaisesRegex(ValueError, "total_size"):
                Plan(self.root, 0)

    def test_digest_sensitive_to_config_and_remote_header(self):
        old = Plan(self.root, 0).digest
        config = self.root / "config.json"
        cfg = json.loads(config.read_text())
        config.write_text(json.dumps(dict(reversed(list(cfg.items()))), indent=1))
        self.assertEqual(old, Plan(self.root, 1).digest)
        cfg["revision"] = "new"
        config.write_text(json.dumps(cfg))
        self.assertNotEqual(old, Plan(self.root, 0).digest)
        make_fixture(self.root, lambda i, h, p: h[S2][HEAD].update(dtype="I32"))
        self.assertNotEqual(old, Plan(self.root, 0).digest)

    def test_malformed_layouts(self):
        def add_unknown(idx, hdr, payload):
            hdr[S2]["extra.weight"] = hdr[S2].pop(HEAD)
            idx["weight_map"]["extra.weight"] = idx["weight_map"].pop(HEAD)

        def remove_tail(idx, hdr, payload):
            hdr[S2]["vision_tower.test"] = hdr[S2].pop(HEAD)
            idx["weight_map"]["vision_tower.test"] = idx["weight_map"].pop(HEAD)

        for bad in (
            lambda i, h, p: i["weight_map"].update({EMBED: "../x.safetensors"}),
            lambda i, h, p: i["weight_map"].update({EMBED: S2}),
            lambda i, h, p: i["weight_map"].update({"missing": S1}),
            lambda i, h, p: h[S1].update({HEAD: h[S2][HEAD]}),
            lambda i, h, p: i["metadata"].update(total_size=7),
            lambda i, h, p: h[S1][EMBED].update(shape=[1000]),
            lambda i, h, p: h[S1][EMBED].update(shape=[True]),
            lambda i, h, p: h[S1][EMBED].update(dtype="XX"),
            lambda i, h, p: h[S1][EMBED].update(data_offsets=[-1, 1]),
            lambda i, h, p: h[S1][EMBED].update(data_offsets=[1, 3]),
            lambda i, h, p: h[S1][EMBED].update(data_offsets=[999, 1001]),
            lambda i, h, p: p[S1].extend(b"junk"),
            lambda i, h, p: p[S2].pop(),
            add_unknown, remove_tail,
        ):
            with self.subTest(case=bad.__code__.co_firstlineno):
                make_fixture(self.root, bad)
                with self.assertRaises(ValueError):
                    Plan(self.root, 0)

    def test_impossible_header_sizes_and_duplicates(self):
        for content in (b"short", struct.pack("<Q", 2**63) + b"{}",
                        struct.pack("<Q", 13) + b'{"x":0,"x":1}'):
            (self.root / S1).write_bytes(content)
            with self.assertRaises(ValueError):
                Plan(self.root, 1)

    def test_mock_lazy_selection(self):
        # Only the MLX API is simulated. Planning uses real binary fixture files.
        rank = Plan(self.root, 1)
        keys, opened = [], []
        class Arrays:
            def __init__(self, header):
                self.header = header

            def __getitem__(self, key):
                keys.append(key)
                s = self.header[key]
                return types.SimpleNamespace(shape=s["shape"], dtype=s["dtype"])

        def read(path):
            self.assertIsInstance(path, str)
            name = Path(path).name
            opened.append(name)
            return Arrays(self.headers[name])

        mx = types.ModuleType("mlx.core")
        mx.load = read
        mx.uint32, mx.uint8, mx.bfloat16 = "U32", "U8", "BF16"
        mlx = types.ModuleType("mlx")
        mlx.core = mx
        with patch.dict(sys.modules, {"mlx": mlx, "mlx.core": mx}):
            prefix = PREFIX + "layers.20."
            data = rank.load(prefix)
            self.assertEqual(set(data), {"attn.weight", "attn.scales"})
            self.assertEqual(set(keys), {prefix + "attn.weight", prefix + "attn.scales"})
            self.assertCountEqual(opened, [S1, S2])
            self.assertEqual(Plan(self.root, 0).load(PREFIX + "embed_tokens.")["weight"].dtype, "BF16")
            self.headers[S2][HEAD]["dtype"] = "U8"
            with self.assertRaisesRegex(ValueError, "schema mismatch"):
                rank.load("language_model.lm_head.")
            (self.root / S2).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed after planning"):
                rank.load("language_model.lm_head.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
