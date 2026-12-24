"""Real EXO routes and wire-call adapter, in-memory HTTP with simulated MLX and peer."""
import asyncio
import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import nemo_local as lab
import httpx
from exo.api.nemosplit import LocalNemoAPI, HOST, MODEL, IDLE_SECONDS
from exo.worker.engines.mlx.nemosplit import NemoPipeline

CHAT = "/v1/chat/completions"
BENCH = "/bench/chat/completions"
LOCAL = "http://" + HOST
USER = {"role": "user", "content": "Check the build."}
BASE = {"model": MODEL, "messages": [USER]}
TOOL = {"type": "function", "function": {"name": "status", "parameters": {
    "type": "object", "properties": {"id": {"type": "integer"}},
    "required": ["id"], "additionalProperties": False}}}
TOOLED = {**BASE, "tools": [TOOL], "parallel_tool_calls": False, "tool_choice": "auto"}
CALL = '[TOOL_CALLS]status[ARGS]{"id":73}'


class Simulated:
    """Model output and peer responses are scripted. No network sockets or weights."""
    def __init__(self, context=32768, cut=20, keep=False, prefill="serial"):
        self.args = SimpleNamespace(rank=0, context=context, cut=cut, keep_loaded=keep,
                                    prefill=prefill, tokens=2048)
        self.stage = SimpleNamespace(cfg=SimpleNamespace(eos_token_id=2), layers=[0] * cut,
                                     verify=Mock(), reset=Mock())
        self.output = "ok"
        self.prompt_tokens = 8
        self.sent = []
        self.formats = []
        self.mx = SimpleNamespace(reset_peak_memory=Mock(), get_peak_memory=lambda: 123)
        self.check_ram = Mock()
        self.io_totals = lambda: (0, 0, 0)
        self.block_size = lambda pos: 128
        self.send = lambda sock, h: self.sent.append(h)
        self.recv = lambda sock: ({"finished": self.sent[-1]["done"]}, b"")
        self.match = Mock()
        self.transfer = Mock(side_effect=lambda sock, stage, ids, pos, last, step: 2 if step else 3)
        self.pipeline = NemoPipeline(self, object(), self.stage, self, self.args)

    @staticmethod
    def require(ok, message):
        if not ok:
            raise ValueError(message)

    def apply_chat_template(self, messages, **opts):
        self.formats.append((messages, opts))
        if not opts["tokenize"]:
            return '[MODEL_SETTINGS]' + json.dumps({"reasoning_effort": opts["reasoning_effort"]}) + '[/MODEL_SETTINGS]'
        return [5] * self.prompt_tokens

    def decode(self, ids, **kw):
        return self.output


def client(api, ip="127.0.0.1", url=LOCAL):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app, client=(ip, 2050)),
                             trust_env=False, base_url=url)


class Controls(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # Synthetic timings must never appear in an operator's benchmark log.
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    @unittest.skipUnless(shutil.which("node"), "Panel script test requires Node.js 20+")
    async def test_panel_script_requests(self):
        sim = Simulated(65536, 21, True, "pipeline")
        api = LocalNemoAPI(sim.pipeline)
        script = Path(__file__).with_name("test_panel.cjs")
        with subprocess.Popen(["node", str(script)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              encoding="utf8") as js:
            try:
                async with client(api) as c:
                    for line in js.stdout:
                        req = json.loads(line)
                        headers = req.get("headers", {})
                        if req["method"] == "POST":
                            headers["Origin"] = LOCAL
                        response = await c.request(req["method"], req["path"], headers=headers,
                                                   content=req.get("body"))
                        self.assertEqual(response.status_code, 200, response.text)
                        js.stdin.write(json.dumps(dict(status=200, data=response.json())) + "\n")
                        js.stdin.flush()
                self.assertEqual(js.wait(timeout=5), 0)
            finally:
                if js.poll() is None:
                    js.kill()
        self.assertTrue(api.closing)
        turns = [(msgs, options) for msgs, options in sim.formats if options["tokenize"]]
        self.assertEqual([[m["content"] for m in msgs] for msgs, _ in turns],
                         [["first"], ["first", "ok", "follow-up"], ["fresh"]])
        self.assertEqual(turns[0][1]["reasoning_effort"], "medium")
        self.assertEqual(sim.sent[0], dict(request=0, length=8, temperature=0.45, top_p=0.92))
        self.assertEqual(sim.sent[2], dict(request=1, length=8, temperature=0., top_p=1.))

    def test_options(self):
        opts, lan = lab.options(["--serve", "local", "peer"])
        self.assertIsNone(lan)
        self.assertEqual((opts.context, opts.cut, opts.prefill, opts.tools, opts.keep_loaded),
                         (32768, 20, "serial", False, False))
        opts, _ = lab.options(["--serve", "local", "peer", "--keep-loaded", "--cut", "21",
                               "--prefill", "pipeline", "--context", "65536", "--tools"])
        with patch.object(Path, "read_text", return_value="/my model\n"):
            self.assertEqual(lab.runtime_args(opts, Path(".")), [
                "split.py", "0", "local", "peer", "--run", "--tokens", "2048", "--context", "65536",
                "--cut", "21", "--prefill", "pipeline", "--keep-loaded", "--model", "/my model"])
        for extras in (["--no-api-key"], ["--allow", "127.0.0.1"], ["--bind", "127.0.0.1"],
                       ["--context", "64000"], ["--cut", "23"], ["--prefill", "bad"]):
            with self.subTest(extras=extras), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                lab.options(["--serve", "local", "peer", *extras])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            lab.options(["--test", "local", "peer", "--bind", "127.0.0.1", "--allow", "127.0.0.1"])

    async def test_card_settings_and_wire(self):
        for ctx, cut, keep, prefill in [(32768, 20, False, "serial"), (65536, 21, True, "pipeline")]:
            sim = Simulated(ctx, cut, keep, prefill)
            api = LocalNemoAPI(sim.pipeline)
            async with client(api) as c:
                cfg = (await c.get("/local/settings")).json()
                self.assertEqual(cfg, dict(context=ctx, cut=cut, prefill=prefill, max_output=2048,
                                           tools_enabled=False, idle_seconds=None if keep else IDLE_SECONDS))
                model, = (await c.get("/v1/models")).json()["data"]
                self.assertEqual((model["id"], model["context_length"]), (MODEL, ctx))
                for i, effort in enumerate(["low", "medium", "high"]):
                    payload = dict(BASE, max_tokens=31, reasoning_effort=effort, temperature=0.4, top_p=0.9)
                    r = await c.post(BENCH, json=payload)
                    self.assertEqual(r.status_code, 200, r.text)
                    self.assertEqual(r.json()["generation_stats"]["prompt_tokens"], 8)
                    self.assertEqual(sim.sent[-2:], [dict(request=i, length=8, temperature=0.4, top_p=0.9), {"done": 2}])
                    self.assertEqual(sim.formats[-1][1]["reasoning_effort"], effort)
                    sim.stage.reset.assert_called_with(8 + 2048)
                r = await c.post(CHAT, json=BASE)
                self.assertEqual(r.status_code, 200)
                self.assertEqual(sim.sent[-2], dict(request=3, length=8, temperature=0., top_p=1.))
                sim.pipeline.close()
                self.assertEqual(sim.sent[-1], {"end": 4})

    async def test_formatted_context_and_history(self):
        for ctx in (32768, 65536):
            sim = Simulated(context=ctx)
            async with client(LocalNemoAPI(sim.pipeline)) as c:
                sim.prompt_tokens = ctx - 2047
                self.assertEqual((await c.post(CHAT, json=BASE)).status_code, 400)
                self.assertFalse(sim.sent)
                sim.prompt_tokens -= 1
                msgs = [USER, {"role": "assistant", "content": "ok"}, USER]
                r = await c.post(CHAT, json=dict(BASE, messages=msgs))
                self.assertEqual(r.status_code, 200, r.text)
                sim.stage.reset.assert_called_once_with(ctx)
                self.assertEqual(sim.formats[-1][0], msgs)
                self.assertEqual(r.json()["usage"]["prompt_tokens"], ctx - 2048)

    async def test_rejected_before_dispatch(self):
        sim = Simulated()
        async with client(LocalNemoAPI(sim.pipeline)) as c:
            for change in ({"temperature": False}, {"temperature": 2.1}, {"temperature": -1}, {"top_p": 0},
                           {"top_p": 1.5}, {"top_p": True}, {"max_tokens": 2049}, {"max_tokens": 0},
                           {"max_tokens": True}, {"reasoning_effort": "xhigh"}, {"top_k": 10}, {"n": True},
                           {"stream": 1}, {"stream_options": {"include_usage": 1}}, {"use_prefix_cache": 1},
                           {"messages": [USER, USER]}, {"messages": [dict(USER, content=[{"type": "image_url"}])]},
                           {"messages": [{"role": "tool", "content": "no"}]}, TOOLED):
                with self.subTest(change=change):
                    self.assertEqual((await c.post(CHAT, json={**BASE, **change})).status_code, 400)
            for raw in ['{"n":1,"n":1}', '{"temperature":NaN}', '{"temperature":1e999}', '{']:
                self.assertEqual((await c.post(CHAT, content=raw,
                                  headers={"Content-Type": "application/json"})).status_code, 400)
            self.assertEqual((await c.post(CHAT, content="x")).status_code, 415)
            self.assertEqual((await c.post(CHAT, json=dict(BASE, pad="x"*1048576))).status_code, 413)
            self.assertEqual((await c.post(CHAT, json=dict(BASE, model="missing"))).status_code, 404)
            self.assertFalse(sim.sent)

    async def test_unapplied_effort_fails_before_dispatch(self):
        sim = Simulated()
        with patch.object(sim, "apply_chat_template", return_value="no settings"):
            async with client(LocalNemoAPI(sim.pipeline)) as c:
                self.assertEqual((await c.post(CHAT, json=dict(BASE, reasoning_effort="high"))).status_code, 400)
        self.assertFalse(sim.sent)
        self.assertFalse(sim.pipeline.failed)

    async def test_tool_roundtrip(self):
        sim = Simulated()
        sim.output = CALL
        async with client(LocalNemoAPI(sim.pipeline, tools_enabled=True)) as c:
            r = await c.post(CHAT, json=TOOLED)
            self.assertEqual(r.status_code, 200, r.text)
            choice = r.json()["choices"][0]
            self.assertEqual(choice["finish_reason"], "tool_calls")
            self.assertEqual(sim.formats[-1][1]["tools"], [TOOL])
            msg = choice["message"]
            call, = msg["tool_calls"]
            self.assertEqual(json.loads(call["function"]["arguments"]), {"id": 73})
            result = dict(role="tool", tool_call_id=call["id"], content="GREEN")
            for messages in [[USER, msg], [USER, result], [USER, msg, dict(result, tool_call_id="other")],
                             [USER, msg, result, msg, result], [USER, msg, dict(result, content=[{}])]]:
                self.assertEqual((await c.post(CHAT, json=dict(TOOLED, messages=messages))).status_code, 400)
            self.assertEqual(sim.pipeline.seq, 1)
            sim.output = "GREEN"
            reply = await c.post(CHAT, json=dict(TOOLED, messages=[USER, msg, result]))
            self.assertEqual(reply.status_code, 200, reply.text)
            self.assertEqual(reply.json()["choices"][0]["message"]["content"], "GREEN")
            self.assertEqual(sim.formats[-1][0][-1], result)
            sim.output = CALL
            stream = await c.post(CHAT, json=dict(TOOLED, stream=True))
            self.assertTrue(stream.text.strip().endswith("data: [DONE]"))
            self.assertIn("tool_calls", stream.text)

    async def test_malformed_tools_and_post_ack_recovery(self):
        sim = Simulated()
        async with client(LocalNemoAPI(sim.pipeline, tools_enabled=True)) as c:
            for change in ({"tools": []}, {"tools": [TOOL, TOOL]}, {"tools": [{}]},
                           {"tool_choice": "required"}, {"parallel_tool_calls": True}):
                self.assertEqual((await c.post(CHAT, json={**TOOLED, **change})).status_code, 400)
            self.assertFalse(sim.sent)
            for bad in (CALL[:-1], CALL+CALL, CALL.replace("status", "bad"), CALL.replace("73", "NaN"),
                        CALL.replace("73", '0,"id":1'), CALL.replace("id", "other"), "unexpected " + CALL):
                sim.output = bad
                self.assertEqual((await c.post(CHAT, json=TOOLED)).status_code, 400)
            sim.output = CALL
            self.assertEqual((await c.post(CHAT, json=dict(TOOLED, max_tokens=1))).status_code, 400)
            self.assertEqual(sim.pipeline.seq, 8)
            self.assertFalse(sim.pipeline.failed)
            sim.output = "ok"
            self.assertEqual((await c.post(CHAT, json=BASE)).status_code, 200)

    async def test_busy_unload_and_failure(self):
        sim = Simulated()
        api = LocalNemoAPI(sim.pipeline)
        started, release = asyncio.Event(), asyncio.Event()
        original = sim.pipeline.generate
        async def pause(cmd):
            started.set()
            await release.wait()
            return await original(cmd)
        unload = dict(json={"unload": True}, headers={"Origin": LOCAL})
        async with client(api) as c:
            with patch.object(sim.pipeline, "generate", pause):
                task = asyncio.create_task(c.post(CHAT, json=BASE))
                await asyncio.wait_for(started.wait(), 2)
                self.assertEqual((await c.post(CHAT, json=BASE)).status_code, 409)
                self.assertEqual((await c.post("/local/unload", **unload)).status_code, 409)
                release.set()
                self.assertEqual((await task).status_code, 200)
            with patch.object(sim, "recv", return_value=({"finished": 0}, b"")):
                self.assertEqual((await c.post(CHAT, json=BASE)).status_code, 503)
                self.assertEqual((await c.get("/v1/models")).status_code, 503)
                self.assertTrue(sim.pipeline.failed)
        api = LocalNemoAPI(Simulated().pipeline)
        async with client(api) as c:
            self.assertEqual((await c.post("/local/unload", json={"unload": True})).status_code, 403)
            self.assertEqual((await c.post("/local/unload", **unload)).status_code, 200)
            self.assertEqual((await c.post(CHAT, json=BASE)).status_code, 503)
            self.assertTrue(api.closing)

    async def test_idle_and_peer_loss(self):
        task = SimpleNamespace(done=lambda: False)
        for keep in (False, True):
            sim = Simulated(keep=keep)
            sim.pipeline.last = time.monotonic() - IDLE_SECONDS - 5
            signals = [([], [], []), ([sim.pipeline.sock], [], [])]
            with patch.object(lab, "POLL_SECONDS", 0), patch.object(lab.select, "select", side_effect=signals):
                await lab.watch(LocalNemoAPI(sim.pipeline), sim.pipeline, task)
            self.assertEqual(sim.pipeline.failed, keep)
            self.assertEqual(sim.check_ram.call_count, int(keep))
        sim = Simulated(keep=True)
        sim.check_ram.side_effect = MemoryError()
        with patch.object(lab, "POLL_SECONDS", 0), patch.object(lab.select, "select", return_value=([], [], [])):
            with self.assertRaises(MemoryError):
                await lab.watch(LocalNemoAPI(sim.pipeline), sim.pipeline, task)


if __name__ == "__main__":
    unittest.main()
