"""Run `python -B -m unittest -v test_lan` from this directory.

Exercise the LAN policy over real TLS on an ephemeral loopback port. The
backend returns fixed JSON. No EXO, model, Mac hardware or LAN peer is used.
"""
import contextlib
import http.client
import io
import json
import os
from pathlib import Path
import socket
import ssl
import stat
import tempfile
import threading
import time
import unittest

from fastapi import FastAPI, Request
import uvicorn

import lan


LOOPBACK = "127.0.0.1"
HOST = LOOPBACK + ":52417"
MODELS = "/v1/models"
CHAT = "/v1/chat/completions"


class LanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.directory = Path(temp.name) / "credentials"
        # Keep generated credentials out of the test log.
        with contextlib.redirect_stdout(io.StringIO()):
            lan.initialize(LOOPBACK, cls.directory)
        cls.policy = lan.parse_args(
            ["--bind", LOOPBACK, "--allow", LOOPBACK], cls.directory
        )
        cls.auth = "Bearer " + (cls.directory / "token").read_text().strip()
        cls.context = ssl.create_default_context(cafile=str(cls.directory / "server.crt"))
        cls.calls = []
        app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

        @app.middleware("http")
        async def enforce(request, call_next):
            denial = cls.policy.reject(request)
            if denial is not None:
                return denial
            return await call_next(request)

        # The catch-all deliberately accepts every tested route. A 404 or
        # 401 from the policy must leave the backend counter untouched.
        @app.api_route("/{path:path}", methods=["GET", "POST"])
        async def backend(request: Request):
            cls.calls.append((request.method, request.url.path))
            if request.url.path == MODELS:
                return {"data": [{"id": "test-model"}]}
            return {"choices": [{"message": {"content": "391"}}]}

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        cls.addClassCleanup(sock.close)
        sock.bind((LOOPBACK, 0))
        cls.port = sock.getsockname()[1]
        config = uvicorn.Config(
            app, host=LOOPBACK, port=cls.port, proxy_headers=False,
            access_log=False, log_level="error", lifespan="off",
            **cls.policy.tls_kwargs,
        )
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()

        def stop():
            server.should_exit = True
            thread.join(timeout=5)
            if thread.is_alive():
                raise RuntimeError("Loopback server did not stop")

        cls.addClassCleanup(stop)
        deadline = time.monotonic() + 10
        while not server.started:
            if not thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("Loopback HTTPS server failed to start")
            time.sleep(0.01)

    def setUp(self):
        self.calls.clear()

    def request(self, method, path, *, host=HOST, origin=None, auth=True):
        headers = {"Host": host, "Content-Type": "application/json"}
        if auth is not None:
            headers["Authorization"] = self.auth if auth is True else auth
        if origin is not None:
            headers["Origin"] = origin
        body = json.dumps({"messages": [{"role": "user", "content": "17 x 23"}]})
        conn = http.client.HTTPSConnection(
            LOOPBACK, self.port, context=self.context, timeout=5
        )
        with contextlib.closing(conn):
            conn.request(method, path, body=body if method == "POST" else None, headers=headers)
            response = conn.getresponse()
            return response.status, json.loads(response.read())

    def test_private_material_and_binding(self):
        self.assertEqual(self.policy.bind, LOOPBACK)
        self.assertTrue((self.directory / "token").read_bytes().strip())
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(self.directory.stat().st_mode), 0o700)
            for name in ("server.key", "token"):
                self.assertEqual((self.directory / name).stat().st_mode & 0o077, 0)

    def test_wildcard_and_multiple_clients_parse_only(self):
        policy = lan.parse_args(
            ["--bind", "0.0.0.0", "--allow", LOOPBACK, "--allow", "192.168.1.4"],
            self.directory,
        )
        self.assertEqual(policy.bind, "0.0.0.0")

    def test_invalid_addresses_rejected(self):
        for bind, allow in (("203.0.113.1", LOOPBACK), (LOOPBACK, "bad-address"),
                            (LOOPBACK, "203.0.113.1")):
            with self.subTest(bind=bind, allow=allow):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises((SystemExit, ValueError)):
                        lan.parse_args(["--bind", bind, "--allow", allow], self.directory)

    def test_authorized_requests_reach_backend(self):
        status, data = self.request("GET", MODELS)
        self.assertEqual(status, 200)
        self.assertEqual(data["data"][0]["id"], "test-model")
        status, data = self.request("POST", CHAT)
        self.assertEqual(status, 200)
        self.assertEqual(data["choices"][0]["message"]["content"], "391")
        self.assertEqual(self.calls, [("GET", MODELS), ("POST", CHAT)])

    def test_missing_or_bad_bearer(self):
        for auth in (None, "Bearer invalid", "Basic invalid"):
            with self.subTest(auth=auth):
                self.assertEqual(self.request("POST", CHAT, auth=auth)[0], 401)
                self.assertFalse(self.calls)

    def test_wrong_host_or_browser_origin(self):
        for headers in ({"host": "unexpected.invalid:52417"},
                        {"origin": "https://unexpected.invalid"}):
            with self.subTest(headers=headers):
                self.assertEqual(self.request("GET", MODELS, **headers)[0], 403)
                self.assertFalse(self.calls)

    def test_disallowed_source(self):
        # Supply only the request metadata to avoid binding a second IP.
        # This check is in-process. The HTTP tests above use actual TLS.
        scope = {
            "type": "http", "scheme": "https", "method": "GET", "path": MODELS,
            "raw_path": MODELS.encode(), "query_string": b"", "server": (LOOPBACK, 52417),
            "headers": [(b"host", HOST.encode()), (b"authorization", self.auth.encode())],
            "client": (LOOPBACK, 42000),
        }
        self.assertIsNone(self.policy.reject(Request(scope)))
        other = Request({**scope, "client": ("192.168.1.9", 42000)})
        self.assertEqual(self.policy.reject(other).status_code, 403)

    def test_other_paths_and_methods_do_not_reach_backend(self):
        for method, path in (("GET", "/"), ("GET", "/docs"), ("GET", CHAT), ("POST", "/local/unload"),
                             ("POST", MODELS), ("POST", "/bench/chat/completions")):
            with self.subTest(method=method, path=path):
                self.assertEqual(self.request(method, path)[0], 404)
                self.assertFalse(self.calls)

    def test_revoked_token_stops_requests_without_restart(self):
        token = self.directory / "token"
        previous = token.read_bytes()
        try:
            token.write_bytes(b"")
            self.assertEqual(self.request("GET", MODELS)[0], 503)
            self.assertFalse(self.calls)
        finally:
            token.write_bytes(previous)


if __name__ == "__main__":
    unittest.main()
