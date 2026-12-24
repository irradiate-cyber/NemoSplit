"""Plan a text-only two-stage split of the MLX NemoChonk Nano checkpoint.

Planning reads JSON and Safetensors headers only. load() returns local lazy
MLX arrays. The caller must strictly install and evaluate them layer by layer
before inference. The layout digest does not verify tensor payload contents.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import stat
from typing import Any


_JSON_LIMIT = 16 * 1024**2
_DTYPES = {
    "U8": ("uint8", 1), "U16": ("uint16", 2), "U32": ("uint32", 4),
    "U64": ("uint64", 8), "I8": ("int8", 1), "I16": ("int16", 2),
    "I32": ("int32", 4), "I64": ("int64", 8), "BOOL": ("bool_", 1),
    "BF16": ("bfloat16", 2), "F16": ("float16", 2), "F32": ("float32", 4),
}
_MODEL = "language_model.model."
_EMBED = _MODEL + "embed_tokens."
_TAIL = (_MODEL + "wide_residual_readout.", _MODEL + "norm.", "language_model.lm_head.")
_LAYERS = tuple(f"{_MODEL}layers.{i}." for i in range(40))
_SKIP = ("vision_tower.", "multi_modal_projector.", "language_model.mtp.")


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _parse(data: bytes) -> dict:
    if len(data) > _JSON_LIMIT:
        raise ValueError("Oversized metadata")
    obj = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


def _signature(path: Path):
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or path.is_symlink():
        raise ValueError(f"Expected regular file {path.name}")
    return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size


def _document(path: Path):
    if _signature(path)[-1] > _JSON_LIMIT:
        raise ValueError(f"Oversized {path.name}")
    return _parse(path.read_bytes())


def _header(path: Path, size: int):
    # Unbuffered so even a small header does not prefetch the first payload.
    with path.open("rb", buffering=0) as f:
        prefix = f.read(8)
        length = int.from_bytes(prefix, "little")
        if len(prefix) != 8 or not 2 <= length <= min(_JSON_LIMIT, size - 8):
            raise ValueError(f"Invalid header length in {path.name}")
        raw = f.read(length)
        if len(raw) != length or not raw.startswith(b"{"):
            raise ValueError(f"Invalid header in {path.name}")
    header = _parse(raw)
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or any(type(v) is not str for v in metadata.values()):
        raise ValueError(f"Invalid Safetensors metadata in {path.name}")
    spans = []
    payload_size = size - length - 8
    for key, spec in header.items():
        if not isinstance(spec, dict) or not key or len(key) > 1024:
            raise ValueError(f"Malformed tensor in {path.name}")
        dtype = spec.get("dtype")
        shape = spec.get("shape")
        offsets = spec.get("data_offsets")
        if not (
            isinstance(dtype, str) and dtype in _DTYPES
            and isinstance(shape, list) and len(shape) <= 16
            and all(type(n) is int and 0 < n < 2**31 for n in shape)
            and isinstance(offsets, list) and len(offsets) == 2
            and all(type(n) is int for n in offsets)
        ):
            raise ValueError(f"Unsupported dtype, shape or byte offsets for {key}")
        start, end = offsets
        if not 0 <= start < end <= payload_size or end - start != math.prod(shape) * _DTYPES[dtype][1]:
            raise ValueError(f"Wrong tensor size or bounds for {key}")
        spans.append((start, end))
    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise ValueError(f"Non-contiguous or overlapping tensors in {path.name}")
        cursor = end
    if cursor != payload_size:
        raise ValueError(f"Unindexed bytes in {path.name}")
    return header


class Plan:
    """Read-only shard layout and local tensor selector for one of two ranks."""

    def __init__(self, root: Path, rank: int, cut: int = 20):
        if type(rank) is not int or rank not in (0, 1):
            raise ValueError("Rank must be 0 or 1")
        self.root = Path(root).expanduser().resolve(strict=True)
        if type(cut) is not int or not 18 <= cut <= 22:
            raise ValueError("Choose a boundary from 18 through 22")
        self.rank = rank
        self.cut = cut
        self.indices = range(cut) if rank == 0 else range(cut, 40)
        self.config = _document(self.root / "config.json")
        if self.config.get("model_type") != "mistral_large5":
            raise ValueError("Expected a mistral_large5 checkpoint")
        index = _document(self.root / "model.safetensors.index.json")
        locations = index.get("weight_map")
        if not isinstance(locations, dict) or not 0 < len(locations) <= 100_000:
            raise ValueError("Missing or oversized weight_map")
        if any(not isinstance(s, str) or not re.fullmatch(
            r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,220}\.safetensors", s
        ) for s in locations.values()):
            raise ValueError("Unsafe shard name in weight_map")
        shards = sorted(set(locations.values()))
        if len(shards) > 128:
            raise ValueError("Unexpected shard count")
        self._stamps = {}
        all_headers = {}
        for name in shards:
            path = self.root / name
            stamp = self._stamps[name] = _signature(path)
            header = _header(path, stamp[-1])
            for key in header:
                if locations.get(key) != name or key in all_headers:
                    raise ValueError(f"Index mismatch or duplicate tensor {key} in {name}")
            all_headers.update(header)
        if all_headers.keys() != locations.keys():
            raise ValueError("Indexed tensors missing from checkpoint")

        def nbytes(key):
            start, end = all_headers[key]["data_offsets"]
            return end - start

        self.full_bytes = sum(map(nbytes, all_headers))
        metadata = index.get("metadata", {})
        # Some exporters count whole verified shards including their headers.
        # The resident weight budget always uses tensor payloads alone.
        disk_bytes = sum(stamp[-1] for stamp in self._stamps.values())
        if not isinstance(metadata, dict) or (
            "total_size" in metadata
            and str(metadata["total_size"]) not in {str(self.full_bytes), str(disk_bytes)}
        ):
            raise ValueError("Index total_size disagrees with Safetensors headers")
        canonical = json.dumps([self.config, locations, all_headers], sort_keys=True,
                               separators=(",", ":"), allow_nan=False)
        self.digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

        stages = [(_EMBED, *_LAYERS[:cut]), (*_LAYERS[cut:], *_TAIL)]
        groups = {p: [] for prefixes in stages for p in prefixes}
        for key in all_headers:
            if key.startswith(_SKIP) or key.endswith((".qscale_weight", ".qscale_act")):
                continue
            prefix = next((p for p in groups if key.startswith(p)), None)
            if prefix is None or len(key) == len(prefix):
                raise ValueError(f"Unexpected text tensor {key}")
            groups[prefix].append(key)
        missing = [p for p, keys in groups.items() if not keys]
        if missing:
            raise ValueError(f"Missing text component {missing[0]}")
        self.total_bytes = sum(nbytes(k) for keys in groups.values() for k in keys)
        self.keys = tuple(k for p in stages[rank] for k in groups[p])
        self.nbytes = sum(map(nbytes, self.keys))
        self._refs = {k: (locations[k], all_headers[k]) for k in self.keys}

    def load(self, prefix: str) -> dict[str, Any]:
        """Return local lazy arrays with prefix removed. Use a trailing dot."""
        if not prefix or not prefix.endswith("."):
            raise ValueError("A tensor namespace ending in a dot is required")
        selected = {}
        for key, (shard, desc) in self._refs.items():
            if key.startswith(prefix):
                selected.setdefault(shard, {})[key] = desc
        if not selected:
            raise ValueError(f"Rank {self.rank} has no weights under {prefix}")

        import mlx.core as mx

        result = {}
        for name, entries in selected.items():
            path = self.root / name
            if _signature(path) != self._stamps[name]:
                raise ValueError(f"Shard changed after planning: {name}")
            # MLX 0.32.5 uses lazy per-tensor loads for a filename. Never pass
            # a Python file object here, which would force eager evaluation.
            arrays = mx.load(str(path))
            for key, spec in entries.items():
                arr = arrays[key]
                expected_dtype = getattr(mx, _DTYPES[spec["dtype"]][0])
                if tuple(arr.shape) != tuple(spec["shape"]) or arr.dtype != expected_dtype:
                    raise ValueError(f"MLX schema mismatch for {key}")
                result[key[len(prefix):]] = arr
            del arrays
        return result
