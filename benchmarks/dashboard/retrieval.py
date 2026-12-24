"""Generate a saved dashboard trial's request or check a saved reply offline."""

import argparse
import hashlib
import json
from pathlib import Path


MODEL = "mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp"
# Record count, padding words, observed formatted tokens, SHA-256 of user text.
CASES = {
    "blue": (2726, 6, 32768, "177be2389424d6a78f0061b4127d80c53544a424a7b6278c07233398fd1f25e5"),
    "violet": (5456, 14, 65536, "d56103bf3e73226df6350d2ceefcfb9e23865b489ffda286e66f6661b02fdfa2"),
    "green": (5456, 14, 65536, "7d9e03b6842612472a85ff9593e9b093b467b83ec1c7175dd300d5585b985309"),
}


def prompt(color):
    count, padding, _, digest = CASES[color]
    text = (
        f"The special object in the archive is a {color} compass. RECORDS_BEGIN "
        + "".join(
            f" Record {i % 1000} describes a cedar tree near a river.\n"
            for i in range(count)
        )
        + " plain" * padding
        + " RECORDS_END What is the special object in the archive? Reply with only its color and noun."
    )
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != digest:
        raise ValueError("The prompt differs from the recorded trial.")
    return text


def request_body(color, model):
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt(color)}],
        "temperature": 0,
        "reasoning_effort": "low",
        "max_tokens": 128,
    }


def check_reply(reply, color):
    if not isinstance(reply, dict) or "error" in reply:
        raise ValueError("Expected a successful chat completion.")
    try:
        answer = reply["choices"][0]["message"]["content"]
        usage = reply["usage"]
        tokens = usage["prompt_tokens"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Missing reply, input count or cached-token count.") from exc
    if not isinstance(answer, str) or answer.strip().lower().strip(".!") != f"{color} compass":
        raise ValueError("Unexpected retrieval answer.")
    if type(tokens) is not int or tokens != CASES[color][2]:
        raise ValueError(f"Expected {CASES[color][2]} formatted input tokens.")
    if type(cached) is not int or cached != 0:
        raise ValueError("Expected zero cached input tokens.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("color", choices=CASES)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--model", default=MODEL, help="Model ID for the generated JSON")
    mode.add_argument("--response", type=Path, help="Check a saved non-streaming response")
    args = parser.parse_args()
    if args.response is None:
        print(json.dumps(request_body(args.color, args.model)))
        return
    try:
        check_reply(json.loads(args.response.read_text(encoding="utf-8-sig")), args.color)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Matched {args.color} compass, {CASES[args.color][2]} input tokens, zero cached.")


if __name__ == "__main__":
    main()
