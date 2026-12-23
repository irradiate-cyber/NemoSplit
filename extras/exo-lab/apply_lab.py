"""Install the EXO 1.0.71 lab edits into a new private controller directory."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile

SOURCE = Path(__file__).resolve().parent
RUNTIME = Path.home() / "Applications" / "NemoSplit"
PIN = "fd707de30b42db4211d15da96b9052e1dc280ed1"
EDITS = json.loads((SOURCE / "edits.json").read_bytes())


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def engine():
    modules = {}
    for name, expected in EDITS["runtime"].items():
        buf = (RUNTIME / name).read_bytes()
        require(digest(buf) == expected, "Incorrect installed NemoSplit revision for " + name)
        if name == "split.py":
            buf = buf.replace(b"def main():", b"def main(on_ready=None):").replace(
                b"            session(sock, stage, tok, a)",
                b"            (on_ready or session)(sock, stage, tok, a)",
            )
            require(buf.count(b"on_ready") == 2, "Invalid engine hook")
        modules["backend/" + name] = buf
    return modules


def patched_source():
    # Verify every source file from the pinned Git tree before writing any.
    files = {}
    with tarfile.open("upstream.tar.gz", "r|*") as archive:
        for member in archive:
            name = member.name.removeprefix("exo-" + PIN + "/")
            if member.isdir() or not (name == "LICENSE" or name.startswith("src/exo/")):
                continue
            require(member.isfile() and name not in files, "Unexpected EXO archive member")
            files[name] = archive.extractfile(member).read()
    inventory = hashlib.sha256()
    for name in sorted(files):
        inventory.update(name.encode() + b"\0" + hashlib.sha256(files[name]).digest())
    require(inventory.hexdigest() == EDITS["source_digest"], "EXO source inventory mismatch")
    for name, (original, patched, edits) in EDITS["patched_files"].items():
        require(digest(files[name]) == original, "Unexpected original file " + name)
        lines = files[name].decode().splitlines(keepends=True)
        for start, stop, text in reversed(edits):
            lines[start:stop] = [text]
        files[name] = "".join(lines).encode()
        require(digest(files[name]) == patched, "Unexpected patch output " + name)
    return files


def main():
    modules = engine()
    if sys.argv[1:] == ["--check-runtime"]:
        print("Verified three NemoSplit runtime modules.")
        return
    require(len(sys.argv) == 1, "Unexpected argument")
    require(Path.cwd() == (RUNTIME.parent / "EXO-NemoLab").resolve(), "Use setup.zsh")
    files = patched_source()
    files.update(modules)
    for entry in (SOURCE / "SHA256SUMS").read_text().splitlines():
        expected, name = entry.split("  ", 1)
        if name.startswith("files/"):
            data = (SOURCE / name).read_bytes()
            require(digest(data) == expected, "Lab source mismatch for " + name)
            files[name.removeprefix("files/")] = data
    for name, data in files.items():
        path = Path(name)
        require(not path.is_absolute() and ".." not in path.parts, "Invalid install path")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as target:
            target.write(data)
    Path("Start-EXO-Nemo.command").chmod(0o700)
    print("Verified the pinned EXO files and installed the lab overlay.")


if __name__ == "__main__":
    main()
