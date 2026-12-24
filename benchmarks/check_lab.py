"""Exercise a local, tools-enabled Lab with a synthetic lookup.

Run on the controller for an isolated test session. No external tool is called.
Use --unload only when you want this test to close the local pair afterward.
"""
import argparse
from http.client import HTTPConnection
import json
import time

HOST = "127.0.0.1"
PORT = 52417
MODEL = "mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp"
CHAT = "/v1/chat/completions"


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def request(path, payload=None, *, expected=200, local=False):
    conn = HTTPConnection(HOST, PORT, timeout=120)
    try:
        headers = {"Content-Type": "application/json"}
        if local:
            headers["Origin"] = f"http://{HOST}:{PORT}"
        if payload is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(payload), headers)
        res = conn.getresponse()
        data = res.read()
        check(res.status == expected, f"{path}: HTTP {res.status} {data[:160]!r}")
        return json.loads(data)
    finally:
        conn.close()


def exercise():
    base = dict(model=MODEL, temperature=0, max_tokens=512, messages=[{
        "role": "user", "content": "Call get_build_status once with build number 73. Then return only its exact result code."}])
    request(CHAT, dict(base, temperature=3), expected=400)
    request(CHAT, dict(base, reasoning_effort="unknown"), expected=400)
    request("/local/unload", {"unload": True}, expected=403)
    body = dict(base, tool_choice="auto", parallel_tool_calls=False, tools=[{"type": "function", "function": {
        "name": "get_build_status", "description": "Look up the test result for a build number.",
        "parameters": {"type": "object", "properties": {"build": {"type": "integer"}},
                       "required": ["build"], "additionalProperties": False}}}])
    first = request(CHAT, body)["choices"][0]
    check(first["finish_reason"] == "tool_calls", "Expected one tool call")
    msg = first["message"]
    call, = msg["tool_calls"]
    fn = call["function"]
    check(call["type"] == "function" and fn["name"] == "get_build_status"
          and json.loads(fn["arguments"]) == {"build": 73}, "Unexpected call")
    body["messages"] = body["messages"] + [
        {"role": "assistant", "content": msg.get("content"), "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": "GREEN-2841"}]
    answer = request(CHAT, body)["choices"][0]["message"]
    check(not answer.get("tool_calls") and "GREEN-2841" in (answer["content"] or ""), "Bad tool result")
    print("PASS sequential function proposal and synthetic result")
    for effort, temp in (("medium", 0.2), ("high", 0.0)):
        req = dict(base, messages=[{"role": "user", "content": "What is 6 times 7? Reply with just the integer."}],
                   temperature=temp, top_p=0.9, reasoning_effort=effort)
        result = request(CHAT, req)
        check("42" in (result["choices"][0]["message"].get("content") or ""), "Missing final answer")
        print("PASS", effort, "temperature", temp, "top_p 0.9", result["usage"]["total_tokens"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unload", action="store_true")
    parser.add_argument("--wait", type=int, default=0, help="Seconds to wait for local startup")
    opts = parser.parse_args()
    deadline = time.monotonic() + opts.wait
    while True:
        try:
            settings = request("/local/settings")
            break
        except ConnectionRefusedError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(1)
    print(settings)
    check(request("/v1/models")["data"][0]["id"] == MODEL, "Wrong model")
    check(settings["tools_enabled"], "Launch a local test session with --tools")
    try:
        exercise()
    finally:
        if opts.unload:
            check(request("/local/unload", {"unload": True}, local=True)["closing"], "Unload declined")
            print("Local unload accepted. Verify both terminals exit.")


if __name__ == "__main__":
    main()
