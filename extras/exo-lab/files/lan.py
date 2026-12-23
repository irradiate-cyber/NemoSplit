"""Explicit LAN mode for EXO NemoLab. The ordinary local launcher needs no keys."""
import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import ipaddress
import os
from pathlib import Path
import re
import secrets
import ssl
import stat

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from fastapi.responses import JSONResponse

SETTINGS = Path.home() / ".config" / "nemosplit-lan"
NETWORKS = tuple(map(ipaddress.IPv4Network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")))
ROUTES = {("GET", "/v1/models"), ("POST", "/v1/chat/completions")}


def address(value):
    ip = ipaddress.IPv4Address(value)
    if not ip.is_loopback and not any(ip in net for net in NETWORKS):
        raise ValueError("Use an exact private LAN IPv4 address")
    return str(ip)


def initialize(ip, directory=SETTINGS):
    ip = address(ip)
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "NemoSplit")])
    now = datetime.now(timezone.utc)
    cert = (x509.CertificateBuilder()
            .subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=5)).not_valid_after(now + timedelta(days=90))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.IPv4Address(ip))]), False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), False)
            .sign(key, hashes.SHA256()))
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    for filename, data in (
        ("server.key", key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                         serialization.NoEncryption())),
        ("server.crt", cert.public_bytes(serialization.Encoding.PEM)),
        ("token", secrets.token_urlsafe(32).encode() + b"\n"),
    ):
        with (directory / filename).open("xb") as out:
            (directory / filename).chmod(0o600)
            out.write(data)


def private(path, folder=False):
    info = path.lstat()
    if not (stat.S_ISDIR if folder else stat.S_ISREG)(info.st_mode):
        raise ValueError(f"Expected a regular file or directory at {path}")
    if os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o077):
        raise ValueError(f"Expected owner-only access to {path}")


def read_token(directory):
    private(directory, folder=True)
    private(directory / "token")
    token = (directory / "token").read_bytes().strip()
    if not re.fullmatch(rb"[A-Za-z0-9_-]{43}", token):
        raise ValueError("Invalid token file")
    return token


@dataclass(frozen=True)
class Policy:
    bind: str
    clients: frozenset[str]
    server_ip: str
    directory: Path
    port: int

    @property
    def tls_kwargs(self):
        return dict(ssl_certfile=str(self.directory / "server.crt"), ssl_keyfile=str(self.directory / "server.key"))

    def reject(self, request):
        h = request.headers
        if (request.scope["scheme"] != "https" or not request.client or request.client.host not in self.clients
                or h.getlist("host") != [f"{self.server_ip}:{self.port}"] or "origin" in h):
            return JSONResponse({"detail": "Forbidden"}, status_code=403)
        auth = h.getlist("authorization")
        try:
            expected = b"Bearer " + read_token(self.directory)
        except (OSError, ValueError):
            return JSONResponse({"detail": "Access disabled"}, status_code=503)
        if len(auth) != 1 or not secrets.compare_digest(auth[0].encode("latin-1"), expected):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401,
                                headers={"WWW-Authenticate": "Bearer"})
        path = request.scope["path"]
        if ((request.method, path) not in ROUTES or request.scope.get("raw_path") != path.encode()
                or request.scope.get("query_string")):
            return JSONResponse({"detail": "Unavailable"}, status_code=404)
        return None


def parse_args(args, directory=SETTINGS, port=52417):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--bind", required=True, action="append")
    parser.add_argument("--allow", required=True, action="append", type=address)
    opts = parser.parse_args(args)
    if len(opts.bind) != 1:
        parser.error("Supply exactly one --bind")
    bind = opts.bind[0]
    try:
        if bind != "0.0.0.0":
            address(bind)
        read_token(directory)
        private(directory / "server.key")
        private(directory / "server.crt")
        cert = x509.load_pem_x509_certificate((directory / "server.crt").read_bytes())
        ips = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        (ip,) = ips.get_values_for_type(x509.IPAddress)
        ip = address(str(ip))
        if bind not in ("0.0.0.0", ip):
            raise ValueError("Bind must match the certificate IPv4 address or be 0.0.0.0")
        if not cert.not_valid_before_utc <= datetime.now(timezone.utc) < cert.not_valid_after_utc:
            raise ValueError("Certificate expired or not yet valid")
        policy = Policy(bind, frozenset(opts.allow), ip, directory, port)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(directory / "server.crt", directory / "server.key", password=b"")
        return policy
    except (OSError, ValueError, x509.ExtensionNotFound) as error:
        parser.error(f"Check LAN settings in {directory}. {error}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("action", choices=["init"])
    parser.add_argument("--ip", required=True, type=address)
    args = parser.parse_args()
    try:
        initialize(args.ip)
    except FileExistsError:
        parser.error(f"Existing {SETTINGS} left alone. Stop the server and move it aside to rotate keys.")
    print(f"Created credentials for {args.ip} in {SETTINGS}. Keep server.key on the controller.")
