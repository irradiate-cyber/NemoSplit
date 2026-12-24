"""NemoChonk over one active Thunderbolt RDMA pair, MLX 0.32.5.

TCP carries bootstrapping, request control, and final confirmation. No model
tensor, index or per-token reply is sent over TCP in RDMA mode.
"""
import contextlib
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile

import wire

PROTOCOL = 6
DEVICE = re.compile(r"rdma_en[0-9]{1,4}")
_ACTIVE = {}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def source_hash():
    h = hashlib.sha256()
    for name in ("fabric.py", "split.py", "wire.py", "weights.py", "benchmark.py", "compare.py"):
        h.update(name.encode() + b"\0")
        h.update(Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def ports(report):
    """Parse ibv_devinfo -v. Apple presents one RDMA port per controller."""
    result = {}
    for chunk in re.split(r"(?m)^\s*hca_id:\s*", report)[1:]:
        if not chunk.strip():
            continue
        name = chunk.split()[0]
        if not DEVICE.fullmatch(name):
            continue
        require(name not in result, "Duplicate HCA")
        if not (re.search(r"(?m)^\s*transport:\s*Thunderbolt\b", chunk, re.I)
                and re.search(r"(?m)^\s*state:\s*PORT_ACTIVE\b", chunk)):
            continue
        addresses = []
        for address in re.findall(r"GID\s*\[\s*\d+\s*\]\s*:\s*(\S+)", chunk):
            try:
                v4 = ipaddress.IPv6Address(address).ipv4_mapped
            except ValueError:
                continue
            if v4 and not v4.is_unspecified:
                addresses.append(str(v4))
        result[name] = addresses
    return result


def choose(report, requested=None):
    active = ports(report)
    if requested:
        require(requested in active, "Selected Thunderbolt RDMA device is not active")
        device = requested
    else:
        require(len(active) == 1, "Expected one PORT_ACTIVE Thunderbolt HCA. Check both Macs, cable and ibv_devinfo -v. Set NEMO_RDMA_DEVICE only to disambiguate multiple active links.")
        device = next(iter(active))
    require(active[device], f"{device} is active but lacks an IPv4-mapped GID. MLX 0.32.5 needs one. No interface settings changed.")
    return device


def discover():
    require(sys.platform == "darwin", "Apple Thunderbolt RDMA requires macOS")
    # Read-only. Never replace a network service or modify interface addresses.
    executable = next((p for p in ("/usr/bin/ibv_devinfo", "/usr/sbin/ibv_devinfo")
                       if os.path.isfile(p)), None)
    require(executable, "Apple ibv_devinfo not found")
    report = subprocess.check_output([executable, "-v"], text=True, timeout=10)
    return choose(report, os.getenv("NEMO_RDMA_DEVICE"))


def exchange(sock, rank, header, data=b""):
    # Opposite order keeps the side channel safe even with small socket buffers.
    if rank == 0:
        wire.send(sock, header, data)
        return wire.recv(sock)
    remote = wire.recv(sock)
    wire.send(sock, header, data)
    return remote


class Bootstrap:
    def __init__(self, sock, rank):
        self.sock, self.rank = sock, rank
        self.calls = 0

    def factory(self, rank, size):
        require((rank, size) == (self.rank, 2), "Unexpected JACCL world")
        return self.gather

    def gather(self, src, n):
        require(type(n) is int and 0 <= n <= wire.MAX_DATA and len(src) == n,
                "Invalid JACCL bootstrap buffer")
        header = {"bootstrap": self.calls, "size": n}
        received, data = exchange(self.sock, self.rank, header, src)
        require(header == received and len(data) == n, "Mismatched JACCL bootstrap")
        self.calls += 1
        return src + data if self.rank == 0 else data + src


@contextlib.contextmanager
def _deadline(seconds):
    # A blocked native call need not release the GIL. Use the kernel timer only
    # in a dedicated macOS worker with no existing alarm or SIGALRM handler.
    if sys.platform != "darwin":
        yield
        return
    require(signal.getsignal(signal.SIGALRM) == signal.SIG_DFL
            and signal.getitimer(signal.ITIMER_REAL) == (0., 0.),
            "Run in a dedicated worker without an existing alarm")
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)


@contextlib.contextmanager
def configuration(rank, devices):
    names = ("MLX_RANK", "MLX_IBV_DEVICES", "MLX_JACCL_COORDINATOR", "MLX_JACCL_RING",
             "JACCL_RANK", "JACCL_IBV_DEVICES", "JACCL_COORDINATOR", "JACCL_RING")
    prior = {k:os.environ.get(k) for k in names}
    with tempfile.TemporaryDirectory(prefix="nemo-jaccl-") as tmp:
        path = Path(tmp)/"ports.json"
        path.write_text(json.dumps([[None,devices[0]], [devices[1],None]]), encoding="ascii")
        try:
            for k in names:
                os.environ.pop(k, None)
            os.environ.update(MLX_RANK=str(rank), MLX_IBV_DEVICES=str(path))
            yield
        finally:
            for k, old in prior.items():
                if old is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old


class Lane:
    """A single process holds one two-rank group and handles one request at a time."""
    def __init__(self, mx, group, rank):
        self.mx, self.dist, self.group, self.rank = mx, mx.distributed, group, rank
        self.types = (mx.bfloat16, mx.float16, mx.float32)
        self.sent = self.received = 0
        self.frames = 0

    def _send(self, array):
        require(0 < array.nbytes <= wire.MAX_DATA, "Invalid RDMA transfer size")
        self.mx.eval(self.dist.send(array, 1-self.rank, group=self.group, stream=self.mx.cpu))
        self.sent += array.nbytes

    def _recv(self, shape, dtype):
        array = self.dist.recv(shape, dtype, 1-self.rank, group=self.group, stream=self.mx.cpu)
        self.mx.eval(array)
        self.received += array.nbytes
        return array

    def ints(self, *values):
        self._send(self.mx.array(list(values), dtype=self.mx.int32))

    def read(self, count):
        return self._recv((count,), self.mx.int32).tolist()

    def smoke(self):
        # Unique challenge on every connection. Check both directions before loading weights.
        with _deadline(45):
            if self.rank == 0:
                nonce = int.from_bytes(os.urandom(3), "big") + 1
                self.ints(PROTOCOL, nonce)
                require(self.read(2) == [nonce, PROTOCOL], "Invalid RDMA round trip")
            else:
                version, nonce = self.read(2)
                require(version == PROTOCOL and 0 < nonce <= 2**24, "Invalid RDMA challenge")
                self.ints(nonce, PROTOCOL)
            for dtype in self.types:
                shape = (1, 1, 3, 3072)
                if self.rank == 0:
                    self._send(self.mx.full(shape, 3, dtype=dtype))
                    require(self.read(1) == [1], "Failed tensor check")
                else:
                    x = self._recv(shape, dtype)
                    ok = bool(self.mx.all(x == 3).item())
                    self.ints(int(ok))
                    require(ok, "JACCL tensor contents differ")
        self.sent = self.received = 0

    def _ack(self, expected, step, last):
        end, seq, token = self.read(3)
        require((end, seq) == (expected, step) and
                (0 <= token < 262144 if last else token == -1), "Invalid RDMA cache or token reply")
        self.frames += 1
        return token if last else None

    def forward(self, x, shared, offset, last, step, *, pipeline=False):
        n = x.shape[1]
        require(self.rank == 0 and tuple(x.shape) == (1,n,3,3072) and 0 < n <= 128,
                "Unexpected activation shape")
        dtype = self.types.index(x.dtype)
        width = 0
        if shared is not None:
            require(shared.ndim == 3 and tuple(shared.shape[:2]) == (1,n), "Bad index shape")
            width = shared.shape[2]
            require(0 < width <= min(8192, offset+n), "Bad index width")
            shared = shared.astype(self.mx.int32)
        with _deadline(150):
            if pipeline:
                require(step == 0, "Only prompt frames may overlap")
                if offset:
                    self._ack(offset, 0, False)
            self.ints(1, offset, step, int(last), n, dtype, width)
            self._send(x)
            if width:
                self._send(shared)
            if pipeline and not last:
                return None
            return self._ack(offset + n, step, last)

    def header(self):
        with _deadline(235):
            tag, pos, step, last, n, dtype, width = self.read(7)
        if tag == 2:
            require((pos,last,n,dtype,width)==(0,0,0,0,0) and 0 < step <= 2048,
                    "Invalid RDMA finish message")
            return {"done":step}
        require(self.rank == 1 and tag == 1 and 0 <= pos < pos+n <= 524288 and 0 <= step < 2048 and last in (0,1)
                and 0 < n <= 128 and 0 <= dtype < len(self.types)
                and 0 <= width <= min(8192,pos+n), "Invalid RDMA header")
        return dict(pos=pos, step=step, last=bool(last), count=n, dtype=dtype, width=width)

    def tensors(self, header):
        n, width, offset = header["count"], header["width"], header["pos"]
        with _deadline(60):
            x = self._recv((1,n,3,3072), self.types[header["dtype"]])
            shared = self._recv((1,n,width), self.mx.int32) if width else None
        if shared is not None:
            require(bool(self.mx.all((shared >= 0) & (shared < offset+n)).item()),
                    "Invalid shared attention index")
        return x, shared

    def reply(self, info):
        with _deadline(60):
            self.ints(info["next"], info["step"], info.get("id", -1))
        self.frames += 1

    def finish(self, count):
        require(self.rank == 0 and type(count) is int and 1 <= count <= 2048, "Invalid output count")
        with _deadline(60):
            self.ints(2, 0, count, 0, 0, 0, 0)


def initialize(sock, rank, mx):
    require(mx.distributed.is_available("jaccl"), "This MLX build lacks JACCL support")
    device = discover()
    remote, raw = exchange(sock, rank, {"rank":rank, "device":device})
    other = remote.get("device")
    require(not raw and type(remote.get("rank")) is int and remote["rank"]==1-rank and isinstance(other,str) and DEVICE.fullmatch(other),
            "Invalid RDMA peer device")
    devices = [device,other] if rank == 0 else [other,device]
    bootstrap = Bootstrap(sock,rank)
    with configuration(rank, devices), _deadline(120):
        group = mx.distributed.init(strict=True, backend="jaccl", all_gather_factory=bootstrap.factory)
    require(bootstrap.calls > 0 and group.size() == 2 and group.rank() == rank,
            "JACCL bootstrap missing or wrong group. Restart in a fresh process.")
    lane = Lane(mx,group,rank)
    lane.smoke()
    print(f"JACCL verified on {device}, rank {rank}/2, {bootstrap.calls} bootstrap exchanges. TCP control only.", flush=True)
    return lane


@contextlib.contextmanager
def active(sock, mode, rank, mx):
    require(mode in ("tcp","rdma") and sock not in _ACTIVE and rank in (0,1), "Unexpected transport")
    lane = initialize(sock,rank,mx) if mode == "rdma" else None
    _ACTIVE[sock] = lane
    try:
        yield lane
    finally:
        del _ACTIVE[sock]
        if lane:
            print(f"JACCL rank {rank}: {lane.frames} model frames, {lane.sent} sent, {lane.received} received (logical bytes)",flush=True)


def current(sock):
    return _ACTIVE.get(sock)


def send(sock, header, data=b""):
    # EXO and the CLI use the same done signal. Send it on the channel the
    # worker is reading between decode steps. Request control stays on TCP.
    lane = current(sock)
    if lane is not None and set(header)=={"done"} and not data:
        lane.finish(header["done"])
    else:
        wire.send(sock,header,data)
