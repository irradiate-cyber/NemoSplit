"""Deterministic Python tracing and boundary-fix tasks for the Nano text decoder.

The target functions and their constants stay fixed across lengths. Only the
surrounding code changes. The last 128 tokens distinguish the two tasks.
"""

LENGTHS = (8192, 16384, 32768, 65536)
_TASKS = {
    "a": ("Trace", "What does available(7) return? Reply only with the decimal integer."),
    "b": ("Fix", "Fix trucks(n) to round up for every nonnegative integer. "
           "Reply only with (n + K) // CAPACITY replacing K with a decimal literal."),
}
_INDEX = " stock count route cargo load item batch sort cost unit price tax fee rate value total"


def _module(count):
    lines = ["PER_BOX = 6", "CAPACITY = 12"]
    for i in range(count):
        if i == count // 3:
            lines.extend(["LOOSE = 2", "def packed(boxes):\n    return boxes * PER_BOX + LOOSE"])
        if i == 2 * count // 3:
            lines.extend(["DAMAGED = 3", "def trucks(n):\n    return (n + 2) // CAPACITY"])
        name = ("pallet", "crate", "parcel", "bin")[i % 4]
        multiplier = 3 + (7 * i) % 23
        offset = 1 + (13 * i) % 19
        lines.append(f"def {name}_{i}(qty):\n    return qty * {multiplier} + {offset}")
    lines.append("def available(boxes):\n    return packed(boxes) - DAMAGED")
    return "\n\n".join(lines)


def _format(tok, source, task, shared="", extra=""):
    tag, question = _TASKS[task]
    content = ("Review the following Python module. Use the definitions exactly as written.\n"
               f"\x60\x60\x60python\n{source}\n# Index{shared}\n# {tag}{extra}\n\x60\x60\x60\n{question}")
    chat = tok.apply_chat_template([{"role": "user", "content": content}],
                                   tokenize=False, add_generation_prompt=True,
                                   reasoning_effort="low")
    return list(tok.encode(chat, add_special_tokens=False))


def _common(a, b):
    return next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)


def fixtures(tokenizer, L):
    """Return two canonical chat inputs and their exact common token count."""
    if type(L) is not int or L not in LENGTHS:
        raise ValueError("unsupported input length")
    goal = L - 128
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)
    # Fit complete functions to the budget. All final adjustments are inside
    # Python comments, so no byte fragments or partial statements can appear.
    cost = (len(enc(_module(144))) - len(enc(_module(16)))) / 128
    count = max(3, int((goal - 384) / cost))
    for _ in range(6):
        source = _module(count)
        pair = [_format(tokenizer, source, task) for task in ("a", "b")]
        same = _common(*pair)
        gap = goal - same
        if 0 <= gap < 2 * cost + 8:
            break
        count = max(3, count + int(gap // cost) - 1)
    else:
        raise ValueError("could not fit a complete Python module")
    words = [" " + w for w in _INDEX.split() if len(enc(" " + w)) == 1]
    if not words:
        words = [w for w in "xyz" if len(enc(w)) == 1]
    if not words:
        raise ValueError("tokenizer does not support single-token comment padding")

    def tags(n):
        if not 0 <= n <= 512:
            raise ValueError("unexpected chat template length")
        return "".join(words[i % len(words)] for i in range(n))

    suffix = [128 - (len(ids) - same) for ids in pair]
    for _ in range(4):
        a, b = [_format(tokenizer, source, task, tags(gap), tags(n))
                for task, n in zip(("a", "b"), suffix)]
        same = _common(a, b)
        if same == goal and len(a) == len(b) == L:
            return a, b, same
        gap += goal - same
        suffix = [n + 128 - (len(ids) - same) for n, ids in zip(suffix, (a, b))]
    raise ValueError("token lengths or shared prefix differ from the contract")


def build(model, length, task):
    from pathlib import Path
    from mlx_lm.tokenizer_utils import load
    from collections import deque
    from hashlib import sha256
    import struct

    tok = load(Path(model).expanduser(), {"trust_remote_code": False, "local_files_only": True})
    recent = deque(maxlen=2)

    class Capture:
        encode = tok.encode

        def apply_chat_template(self, messages, **kwargs):
            recent.append(messages)
            return tok.apply_chat_template(messages, **kwargs)

    a, b, n = fixtures(Capture(), length)
    if n != length - 128 or n % 128 or a[:n] != b[:n]:
        raise ValueError("Unexpected prefix boundary for this tokenizer")
    expected = {
        8192: ("46d380014021", "8c1104dcce26"),
        16384: ("6b3ce7e2f5da", "14d21282165b"),
        32768: ("c33f95201d3c", "43589e744e58"),
        65536: ("8c64ea74a388", "d50fef632715"),
    }
    for ids, digest in zip((a, b), expected[length], strict=True):
        if not sha256(struct.pack(f">{length}I", *ids)).hexdigest().startswith(digest):
            raise ValueError("Token IDs differ from the published fixture")
    messages = recent[0 if task == "trace" else 1]
    return dict(model=Path(model).name, messages=messages, temperature=0, max_tokens=128,
                stream=True, stream_options={"include_usage": True},
                chat_template_kwargs={"reasoning_effort": "low"})


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Path to the local oQ4e checkpoint")
    parser.add_argument("length", type=int, choices=LENGTHS)
    parser.add_argument("task", choices=("trace","fix"))
    args = parser.parse_args()
    print(json.dumps(build(args.model, args.length, args.task)))
