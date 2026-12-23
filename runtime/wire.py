"""One unencrypted, point-to-point connection between two trusted Macs.

Supply the current bridge0 addresses explicitly. IP filtering does not
authenticate a peer. Use a dedicated cable and non-sensitive test prompts.
"""

import ipaddress
import json
import math
import socket
import struct
import subprocess
import sys
import time
from contextlib import contextmanager


PORT = 52416
TIMEOUT = 240
MAX_HEADER = 4096
MAX_DATA = 8 * 1024 * 1024
_PREFIX = struct.Struct("!4sII")
_MAGIC = b"NS01"
_BRIDGE = "bridge0"


def _bridge_index(rank, local, peer):
    if type(rank) is not int or rank not in (0, 1) or local == peer:
        raise ValueError("Expected rank 0 or 1 and two different bridge addresses")
    for ip in (local, peer):
        if (not isinstance(ip, str) or not ipaddress.IPv4Address(ip).is_link_local
                or ip.split(".")[2] in ("0", "255")):
            raise ValueError("Expected a usable IPv4 link-local address")
    if sys.platform != "darwin":
        raise RuntimeError("Live connections require macOS")
    current = subprocess.check_output(
        ["/usr/sbin/ipconfig", "getifaddr", _BRIDGE], text=True, timeout=5
    ).strip()
    if current != local:
        raise RuntimeError("Local address does not match bridge0")
    route = subprocess.check_output(
        ["/sbin/route", "-n", "get", peer], text=True, timeout=5
    )
    interfaces = [line.split() for line in route.splitlines()
                  if line.lstrip().startswith("interface:")]
    if interfaces != [["interface:", _BRIDGE]]:
        raise RuntimeError("Peer route is not on bridge0")
    return socket.if_nametoindex(_BRIDGE)


def _left(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("NemoSplit deadline exceeded")
    return seconds


@contextmanager
def connect(rank, local, peer):
    """Rank 1 accepts once, rank 0 retries a refused connection until timeout."""
    index = _bridge_index(rank, local, peer)
    deadline = time.monotonic() + TIMEOUT
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as link:
            # Darwin netinet/in.h defines IP_BOUND_IF as 25.
            link.setsockopt(socket.IPPROTO_IP, getattr(socket, "IP_BOUND_IF", 25), index)
            link.settimeout(_left(deadline))
            if rank == 1:
                link.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                link.bind((local, PORT))
                link.listen(1)
                conn, address = link.accept()
                break
            link.bind((local, 0))
            try:
                link.connect((peer, PORT))
            except ConnectionRefusedError:
                time.sleep(min(0.5, _left(deadline)))
                continue
            link.settimeout(TIMEOUT)
            link.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            yield link
            return
    # The listener is closed before checking or processing the sole connection.
    with conn:
        if address[0] != peer or conn.getsockname() != (local, PORT):
            raise ConnectionError("Unexpected bridge endpoint")
        conn.settimeout(TIMEOUT)
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        yield conn


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def _header(raw):
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_object,
                         parse_constant=_finite, parse_float=_finite)
    except RecursionError as exc:
        raise ValueError("JSON nesting too deep") from exc
    if not isinstance(obj, dict):
        raise ValueError("Frame header must be a JSON object")
    return obj


def send(sock, header_dict, data=b""):
    """Send a bounded JSON object and an optional contiguous byte buffer."""
    payload = memoryview(data).cast("B")
    if len(payload) > MAX_DATA:
        raise ValueError("Payload exceeds 8 MiB")
    if not isinstance(header_dict, dict) or not all(isinstance(k, str) for k in header_dict):
        raise ValueError("Expected an object with string keys")
    header = json.dumps(header_dict, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(header) > MAX_HEADER:
        raise ValueError("Header exceeds 4 KiB")
    sock.sendall(_PREFIX.pack(_MAGIC, len(header), len(payload)) + header)
    if payload:
        sock.sendall(payload)


def _exact(sock, size, deadline):
    buf = bytearray(size)
    remaining = memoryview(buf)
    while remaining:
        sock.settimeout(_left(deadline))
        n = sock.recv_into(remaining)
        if not n:
            raise EOFError("Peer closed before the frame was complete")
        remaining = remaining[n:]
    return bytes(buf)


def recv(sock):
    """Receive one frame under one deadline. Close the connection on any error."""
    previous = sock.gettimeout()
    deadline = time.monotonic() + (TIMEOUT if previous is None else min(previous, TIMEOUT))
    try:
        magic, n, size = _PREFIX.unpack(_exact(sock, _PREFIX.size, deadline))
        if magic != _MAGIC or not 2 <= n <= MAX_HEADER or size > MAX_DATA:
            raise ValueError("Invalid NemoSplit frame prefix or length")
        header = _header(_exact(sock, n, deadline))
        return header, _exact(sock, size, deadline)
    finally:
        sock.settimeout(previous)
