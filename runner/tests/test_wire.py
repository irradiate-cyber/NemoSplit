"""Framing tests on local socket pairs. Mac route and bind tests use mocks."""

import socket
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wire


class WireTests(unittest.TestCase):
    def setUp(self):
        self.tx, self.rx = socket.socketpair()
        for end in (self.tx, self.rx):
            self.addCleanup(end.close)
            end.settimeout(3)

    def test_pipelined(self):
        wire.send(self.tx, {"step": 1, "tag": "Î±", "shape": [1, 3, 3072]}, b"\0\xff")
        wire.send(self.tx, {})
        self.assertEqual(wire.recv(self.rx),
                         ({"step": 1, "tag": "Î±", "shape": [1, 3, 3072]}, b"\0\xff"))
        self.assertEqual(wire.recv(self.rx), ({}, b""))
        self.assertEqual(self.rx.gettimeout(), 3)

    def test_exact_limits(self):
        header = {"k": "x" * (wire.MAX_HEADER - 8)}
        data = b"x" * wire.MAX_DATA
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(wire.send, self.tx, header, data)
            self.assertEqual(wire.recv(self.rx), (header, data))
            future.result()

    def test_invalid_sender(self):
        for header, data in [({"k": "x" * 4089}, b""), ({}, b"x" * (wire.MAX_DATA + 1)),
                             ([], b""), ({0: "key"}, b""), ({"n": float("nan")}, b"")]:
            with self.assertRaises(ValueError):
                wire.send(self.tx, header, data)
        wire.send(self.tx, {"ok": True})
        self.assertEqual(wire.recv(self.rx), ({"ok": True}, b""))

    def test_invalid_length_before_payload(self):
        for magic, n, size in [(b"NOPE", 2, 0), (wire._MAGIC, 1, 0),
                               (wire._MAGIC, 4097, 0), (wire._MAGIC, 2, 8388609)]:
            self.tx.sendall(wire._PREFIX.pack(magic, n, size))
            with self.assertRaises(ValueError):
                wire.recv(self.rx)

    def test_bad_header_before_payload(self):
        for raw in (b"[]", b"xx", b"\xff\xff", b'{"a":1,"a":2}', b'{"x":NaN}',
                    b'{"z":1e9999}', b'{"n":Infinity}', b"[" * 2000 + b"]" * 2000):
            self.tx.sendall(wire._PREFIX.pack(wire._MAGIC, len(raw), 5) + raw)
            with self.assertRaises(ValueError):
                wire.recv(self.rx)

    def test_truncated(self):
        self.tx.sendall(wire._PREFIX.pack(wire._MAGIC, 2, 5) + b"{}xx")
        self.tx.shutdown(socket.SHUT_WR)
        with self.assertRaises(EOFError):
            wire.recv(self.rx)

    def test_deadline(self):
        self.rx.settimeout(0.05)
        self.tx.sendall(b"N")
        with self.assertRaises(TimeoutError):
            wire.recv(self.rx)
        self.assertAlmostEqual(self.rx.gettimeout(), 0.05)


class EndpointTests(unittest.TestCase):
    local, peer = "169.254.61.10", "169.254.61.11"

    def test_reject_bad_addresses_and_rank_before_socket(self):
        with patch.object(wire.socket, "socket") as dial:
            for item in [(0, self.local, self.local), (1, self.local, "localhost"),
                         (0, "::1", self.peer), (0, self.local, "10.0.0.1"),
                         (1, "169.254.0.3", self.peer), (2, self.local, self.peer)]:
                with self.assertRaises(ValueError), wire.connect(*item):
                    self.fail("unexpected connection")
            dial.assert_not_called()

    def test_route_check(self):
        with patch.object(wire.sys, "platform", "darwin"), \
                patch.object(wire.subprocess, "check_output") as output, \
                patch.object(wire.socket, "if_nametoindex", return_value=7):
            output.side_effect = [self.peer, self.local, "interface: en0",
                                  self.local, "interface: bridge0\n"]
            for _ in range(2):
                with self.assertRaises(RuntimeError):
                    wire._bridge_index(0, self.local, self.peer)
            self.assertEqual(wire._bridge_index(0, self.local, self.peer), 7)
            self.assertEqual(output.call_args.args[0], ["/sbin/route", "-n", "get", self.peer])

    def test_listener_once(self):
        for allowed in (False, True):
            with patch.object(wire, "_bridge_index", return_value=7), \
                    patch.object(wire.socket, "socket") as factory:
                listener = factory.return_value.__enter__.return_value
                accepted = MagicMock()
                accepted.getsockname.return_value = (self.local, 52416)
                listener.accept.return_value = accepted, (self.peer if allowed else "169.254.61.12", 2000)
                if allowed:
                    with wire.connect(1, self.local, self.peer) as sock:
                        factory.return_value.__exit__.assert_called_once()
                        self.assertIs(sock, accepted)
                        accepted.settimeout.assert_called_with(240)
                else:
                    with self.assertRaises(ConnectionError), wire.connect(1, self.local, self.peer):
                        self.fail("unexpected peer")
                accepted.__exit__.assert_called_once()
                listener.bind.assert_called_once_with((self.local, 52416))
                listener.accept.assert_called_once()

    def test_client_retry(self):
        with patch.object(wire, "_bridge_index", return_value=7), \
                patch.object(wire.time, "sleep") as pause, \
                patch.object(wire.socket, "socket") as factory:
            link = factory.return_value.__enter__.return_value
            link.connect.side_effect = [ConnectionRefusedError, None]
            with wire.connect(0, self.local, self.peer) as sock:
                self.assertIs(sock, link)
                link.bind.assert_called_with((self.local, 0))
                link.connect.assert_called_with((self.peer, 52416))
            pause.assert_called_once()
            self.assertEqual(factory.return_value.__exit__.call_count, 2)


if __name__ == "__main__":
    unittest.main()
