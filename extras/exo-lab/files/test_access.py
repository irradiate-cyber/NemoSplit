"""In-process ASGI tests for restricted LAN access. No real network peer or GPU."""
import contextlib
from hashlib import sha256
import io
from pathlib import Path
import secrets
import tempfile
import unittest

import nemo_local
from exo.api.nemosplit import LocalNemoAPI, HOST, PORT
import lan
from test_controls import Simulated, BASE, CHAT, BENCH, client


IP, PEER, OTHER = "10.20.30.10", "10.20.30.11", "10.20.30.12"
URL = f"https://{IP}:{PORT}"
SUBNET = ["--bind", IP, "--allow-subnet", "10.20.30.0/24"]
EXACT = ["--bind", IP, "--allow", PEER]


class Access(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.cfg = Path(self.enterContext(tempfile.TemporaryDirectory())) / "lan"
        lan.initialize(IP, self.cfg)
        self.token = lan.read_token(self.cfg)
        self.auth = {"Authorization": "Bearer " + self.token.decode()}
        self.sim = Simulated()

    def make(self, options):
        return LocalNemoAPI(self.sim.pipeline, lan=lan.parse_args(options, self.cfg))

    def test_invalid_scope(self):
        for args in [SUBNET + ["--allow", PEER], SUBNET + SUBNET[2:], EXACT + EXACT[:2],
                     ["--bind", "0.0.0.0", "--allow", PEER, "--no-api-key"],
                     ["--bind", "0.0.0.0", *SUBNET[2:]], EXACT + ["--no-api-key", "--no-api-key"],
                     ["--bind", OTHER, "--allow", PEER], ["--allow", OTHER], ["--bind", IP],
                     *[SUBNET[:-1] + [net] for net in ("10.20.0.0/16", "10.20.30.128/25",
                       "10.20.30.5/24", "127.0.0.0/24", "0.0.0.0/0", "::/0", "203.0.113.0/24")]]:
            with self.subTest(args=args), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.make(args)
        self.assertEqual(len(lan.parse_args(SUBNET, self.cfg).clients), 254)
        self.assertTrue(lan.parse_args(EXACT, self.cfg).key_required)
        self.assertFalse(lan.parse_args(EXACT + ["--no-api-key"], self.cfg).key_required)

    async def test_lan_both_modes(self):
        for keyless in (False, True):
            api = self.make(SUBNET + (["--no-api-key"] if keyless else []))
            headers = {} if keyless else self.auth
            for source in ["10.20.30.0", "10.20.30.255", "10.20.31.4", "127.0.0.1"]:
                async with client(api, source, URL) as c:
                    r = await c.post(CHAT, json=BASE, headers={**headers, "X-Forwarded-For": PEER})
                    self.assertEqual(r.status_code, 403)
            async with client(api, PEER, URL.replace("https:", "http:")) as c:
                self.assertEqual((await c.get("/v1/models", headers=headers)).status_code, 403)
            async with client(api, PEER, URL) as c:
                for extra in ({"Host": HOST}, {"Origin": URL}, {"Origin": "https://example.invalid"}):
                    self.assertEqual((await c.post(CHAT, json=BASE, headers={**headers, **extra})).status_code, 403)
                for path in ("/", "/local/settings", "/local/unload", "/models", "/v1/models?a=b", "/v1/%6dodels"):
                    self.assertEqual((await c.get(path, headers=headers)).status_code, 404)
                for path in ("/local/unload", BENCH, "/v1/models"):
                    self.assertEqual((await c.post(path, json={"unload": True}, headers=headers)).status_code, 404)
                self.assertFalse(api.closing)
                dup = list(self.auth.items()) * 2
                self.assertEqual((await c.get("/v1/models", headers=dup)).status_code, 401)
                self.assertEqual((await c.get("/v1/models")).status_code, 200 if keyless else 401)
                r = await c.get("/v1/models", headers={"Authorization": "Bearer placeholder"})
                self.assertEqual(r.status_code, 200 if keyless else 401)
                self.assertEqual(self.sim.pipeline.seq, int(keyless))
                r = await c.post(CHAT, headers=headers, json=BASE)
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(r.json()["choices"][0]["message"]["content"], "ok")
                (self.cfg / "token").write_bytes(b"")
                self.assertEqual((await c.post(CHAT, json=BASE, headers=headers)).status_code, 503)
                (self.cfg / "token").write_bytes(self.token)
                self.assertEqual(self.sim.pipeline.seq, int(keyless) + 1)

    async def test_individual_client_revocation(self):
        api = self.make(EXACT + ["--allow", OTHER])
        device = secrets.token_urlsafe(32)
        auth = {"Authorization": "Bearer " + device}
        path = self.cfg / "clients.sha256"
        path.write_text(f"{PEER} {sha256(device.encode()).hexdigest()}\n", encoding="ascii")
        path.chmod(0o600)
        async with client(api, OTHER, URL) as c:
            self.assertEqual((await c.post(CHAT, json=BASE, headers=auth)).status_code, 401)
        async with client(api, PEER, URL) as c:
            self.assertEqual((await c.post(CHAT, json=BASE, headers=auth)).status_code, 200)
            path.write_bytes(b"")
            self.assertEqual((await c.post(CHAT, json=BASE, headers=auth)).status_code, 401)
            self.assertEqual((await c.get("/v1/models", headers=self.auth)).status_code, 200)
            self.assertEqual(self.sim.pipeline.seq, 1)

    async def test_local_spoofed_source(self):
        api = LocalNemoAPI(self.sim.pipeline)
        async with client(api, PEER) as c:
            self.assertEqual((await c.post("/local/unload", json={"unload": True},
                                           headers={"Origin": "http://" + HOST})).status_code, 403)
            self.assertFalse(api.closing)


if __name__ == "__main__":
    unittest.main()
