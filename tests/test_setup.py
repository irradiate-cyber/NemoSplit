"""Exercise the actual Bash wrapper with a disposable home and fake Mac tools."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
BASH = (Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe"
        if os.name == "nt" else Path("/bin/bash"))
CHECKPOINT = ".lmstudio/models/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp"


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf8", newline="\n")
    path.chmod(0o700)


@unittest.skipUnless(BASH.is_file(), "Requires Bash")
class Setup(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(prefix="NemoSplit ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.home = self.root / "test home"
        self.model = self.home / CHECKPOINT
        self.base = self.home / "Applications/NemoSplit"
        self.overlay = self.home / "Applications/NemoRDMA"
        self.shards = [f"model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)]
        for name in ("config.json", "tokenizer.json", *self.shards):
            write(self.model / name, "fixture")
        write(self.model / "model.safetensors.index.json", json.dumps({
            "metadata": {"total_size": 7 * len(self.shards)},
            "weight_map": {f"layer.{i}.weight": name for i, name in enumerate(self.shards * 2)}}, indent=2))
        shutil.copyfile(ROOT / "setup.sh", self.root / "setup.sh")
        # The fixture never contains the actual downloader or any real runner.
        manifest = []
        files = [p.relative_to(ROOT).as_posix() for p in (*ROOT.glob("runner/*.py"), *ROOT.glob("runtime/*")) if p.is_file()]
        for relative in sorted(files + ["extras/exo-lab/setup.zsh"]):
            write(self.root / relative, "exit 99\n")
            digest = hashlib.sha256((self.root / relative).read_bytes()).hexdigest()
            manifest.append(f"{digest}  {relative}\n")
        write(self.root / "SHA256SUMS", "".join(manifest))
        write(self.root / "bin/uname", '#!/bin/bash\nif [[ $1 == -s ]]; then echo Darwin; else echo arm64; fi\n')
        write(self.root / "bin/ipconfig", '#!/bin/bash\necho "${BRIDGE-169.254.8.2}"\n')
        if os.name == "nt":
            write(self.root / "bin/shasum", '#!/bin/bash\nshift 2\nexec sha256sum "$@"\n')
        write(self.root / "bin/zsh", f'#!/bin/bash\nmodel="$HOME/{CHECKPOINT}"\n' + r'''
set -eu
if [[ $1 == -f && $2 == "$PWD/extras/exo-lab/setup.zsh" && $# == 2 ]]; then
    [[ -e "$HOME/Applications/NemoRDMA/launch.py" && $(cat "$HOME/Applications/NemoSplit/rank.txt") == 0 ]] || exit 95
    lab="$HOME/Applications/EXO-NemoLab"
    mkdir -p "$lab/deps"
    echo 'lab' >> "$HOME/calls"
    if [[ -n "${FAIL_LAB:-}" ]]; then touch "$lab/upstream.tar.gz"; exit 93; fi
    printf '%s\n' '#!/bin/bash' 'touch "$HOME/started"' > "$lab/Start-EXO-Nemo.command"
    chmod +x "$lab/Start-EXO-Nemo.command"
    exit 0
fi
[[ $1 == -f && $2 == runtime/setup.zsh && $# == 3 ]] || exit 90
echo "$3" >> "$HOME/calls"
[[ -z "${FAIL_SETUP:-}" ]] || exit 92
dest="$HOME/Applications/NemoSplit"
mkdir -p "$dest/venv/bin"
cp runtime/*.py "$dest/"
echo "$model" > "$dest/model-dir.txt"
if [[ $3 == worker ]]; then
    echo 1 > "$dest/rank.txt"
    launcher=Start-Worker.command
else
    echo 0 > "$dest/rank.txt"
    launcher=Ask-Controller.command
fi
printf '%s\n' '#!/bin/bash' 'touch "$HOME/started"' > "$dest/$launcher"
cat > "$dest/venv/bin/python" <<'END'
#!/bin/bash
[[ $# == 3 && $1 == -Bs && $2 == "$HOME/Applications/NemoRDMA/launch.py" && $3 == check ]] || exit 94
if [[ -n "${FAIL_RDMA:-}" ]]; then echo 'No mapped GID'; exit 1; fi
echo 'RDMA port tested'
END
chmod +x "$dest/venv/bin/python" "$dest/$launcher"
''')

    def invoke(self, *args, ok=True, **settings):
        cmd = 'export HOME="$PWD/test home" PATH="$PWD/bin:$PATH"; exec bash ./setup.sh "$@"'
        env = {k: v for k, v in os.environ.items() if k not in {"BASH_ENV", "CDPATH", "ENV"}}
        result = subprocess.run([str(BASH), "--noprofile", "--norc", "-c", cmd, "test", *args],
                                cwd=self.root, env={**env, **settings}, text=True, capture_output=True, timeout=35)
        self.assertEqual(result.returncode == 0, ok, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_fresh_and_repeat(self):
        write(self.root / "runner/local.py", "private")
        report = self.invoke("worker")
        self.assertIn("rank 1", report)
        self.assertIn("~/Applications/NemoSplit/Ask-Controller.command 169.254.8.2", report)
        self.assertNotIn("Start-Worker.command", report)
        self.assertEqual(len(list(self.overlay.glob("*.py"))), 9)
        self.assertFalse((self.overlay / "local.py").exists())
        again = self.invoke("worker", BRIDGE="169.254.254.255")
        self.assertIn("RDMA port tested", again)
        self.assertIn("Ask-Controller.command 169.254.254.255", again)
        self.assertNotIn("169.254.8.2", again)
        self.assertIn("role differs", self.invoke("controller", ok=False))
        self.assertEqual((self.home / "calls").read_text(), "worker\n")
        self.assertFalse((self.home / "started").exists())

    def test_preflight_and_fallback(self):
        check = self.invoke("controller", "--check")
        self.assertIn("169.254.8.2", check)
        self.assertNotIn(".command", check)
        self.assertFalse((self.home / "Applications").exists())
        self.assertFalse((self.home / "calls").exists())
        report = self.invoke("controller", FAIL_RDMA="1")
        self.assertIn("No mapped GID", report)
        self.assertIn("link 0 PEER tcp", report)
        self.assertIn("~/Applications/NemoSplit/Start-Worker.command 169.254.8.2", report)
        self.assertNotIn("Ask-Controller.command", report)
        self.assertNotIn("Start-EXO-Nemo.command", report)
        changed = self.invoke("controller", "--check", BRIDGE="169.254.1.0")
        self.assertIn("Start-Worker.command 169.254.1.0", changed)
        self.assertNotIn("169.254.8.2", changed)
        self.assertFalse((self.home / "started").exists())

    def test_no_launch_commands_for_unusable_bridge(self):
        self.invoke("controller")
        for address in ("", "192.168.0.20", "169.254.0.1", "169.254.255.1",
                        "169.254.2.256", "169.254.3.4; echo bad"):
            with self.subTest(address=address):
                report = self.invoke("controller", "--check", BRIDGE=address)
                self.assertIn("Check the cable", report)
                self.assertIn("bash setup.sh controller --check", report)
                self.assertNotIn(".command", report)
                self.assertNotIn("echo bad", report)
        self.assertFalse((self.home / "started").exists())

    def test_invalid_arguments_and_missing_weights(self):
        self.invoke("master", ok=False)
        self.invoke("controller", "--force", ok=False)
        (self.model / self.shards[1]).unlink()
        for args in (("worker",), ("worker", "--check")):
            self.assertIn("1 of 3 weight files are missing", self.invoke(*args, ok=False))
        self.assertFalse((self.home / "calls").exists())
        self.assertFalse((self.home / "Applications").exists())

    def test_truncated_or_unlisted_weights(self):
        write(self.model / self.shards[2], "cut")
        self.assertIn("Found 17 of 21 bytes", self.invoke("worker", ok=False))
        write(self.model / "model.safetensors.index.json", "{}")
        self.assertIn("No weight files listed", self.invoke("worker", ok=False))
        self.assertFalse((self.home / "calls").exists())

    def test_bad_checksum(self):
        write(self.root / "runner/launch.py", "changed")
        self.assertIn("Checksum mismatch", self.invoke("worker", ok=False))
        self.assertFalse((self.home / "calls").exists())

    def test_incomplete_manifest(self):
        manifest = self.root / "SHA256SUMS"
        write(manifest, "".join(s for s in manifest.read_text().splitlines(True) if "launch.py" not in s))
        self.assertIn("Missing checksum", self.invoke("worker", ok=False))
        self.assertFalse((self.home / "calls").exists())

    def test_failed_runtime_does_not_install_overlay(self):
        self.invoke("controller", "--with-exo-lab", FAIL_SETUP="1", ok=False)
        self.assertFalse(self.overlay.exists())
        self.assertFalse((self.home / "Applications/EXO-NemoLab").exists())

    def test_lab_is_controller_only_and_opt_in(self):
        self.invoke("worker", "--with-exo-lab", ok=False)
        self.assertFalse((self.home / "calls").exists())
        report = self.invoke("controller", "--with-exo-lab")
        self.assertIn("NEMO_CONTEXT=32768 NEMO_PREFILL=serial ~/Applications/NemoSplit/Start-Worker.command 169.254.8.2", report)
        self.assertIn("~/Applications/EXO-NemoLab/Start-EXO-Nemo.command\n", report)
        self.assertIn("http://127.0.0.1:52417/", report)
        self.assertNotIn("Standalone TCP chat", report)
        self.assertFalse((self.home / "started").exists())
        self.assertEqual((self.home / "calls").read_text(), "controller\nlab\n")
        self.assertIn("without the add-on", self.invoke("controller", "--with-exo-lab", ok=False))
        again = self.invoke("controller", "--check")
        self.assertNotIn("incomplete", again)
        self.assertIn("Standalone TCP chat", again)
        self.assertIn("Start-EXO-Nemo.command", again)
        self.assertEqual((self.home / "calls").read_text(), "controller\nlab\n")

    def test_existing_lab_blocks_before_install(self):
        write(self.home / "Applications/EXO-NemoLab/old.txt", "previous")
        self.assertIn("EXO-NemoLab is incomplete", self.invoke("controller", "--with-exo-lab", ok=False))
        self.assertFalse(self.base.exists())
        self.assertFalse(self.overlay.exists())
        self.assertEqual((self.home / "Applications/EXO-NemoLab/old.txt").read_text(), "previous")

    def move_aside(self, report):
        """Run the exact command that setup printed."""
        (command,) = [s.strip() for s in report.splitlines() if s.startswith("  mv ")]
        subprocess.run([str(BASH), "--noprofile", "--norc", "-c", command], cwd=self.root, check=True, timeout=35)

    def test_recover_from_failed_lab(self):
        self.invoke("controller", "--with-exo-lab", FAIL_LAB="1", ok=False)
        self.assertIn("Warning. EXO NemoLab", self.invoke("controller"))
        self.move_aside(self.invoke("controller", "--with-exo-lab", ok=False))
        self.assertEqual(len(list(self.home.glob("Applications/EXO-NemoLab.old-*/upstream.tar.gz"))), 1)
        self.invoke("controller", "--with-exo-lab")
        self.assertNotIn("incomplete", self.invoke("controller"))
        self.assertEqual((self.home / "calls").read_text(), "controller\nlab\nlab\n")

    def test_recover_from_failed_runtime(self):
        write(self.base / ".setup/uv.tar.gz", "partial")
        self.move_aside(self.invoke("worker", ok=False))
        self.assertIn("rank 1", self.invoke("worker"))

    def test_update_keeps_results(self):
        self.invoke("worker")
        write(self.overlay / "launch.py", "earlier version")
        write(self.overlay / "results/pair01-tcp.jsonl", "mine")
        self.move_aside(self.invoke("worker", ok=False))
        self.invoke("worker")
        (saved,) = self.home.glob("Applications/NemoRDMA.old-*/results/pair01-tcp.jsonl")
        self.assertEqual(saved.read_text(), "mine")
        self.assertEqual((self.home / "calls").read_text(), "worker\n")

    def test_modified_installation_preserved(self):
        self.invoke("worker")
        write(self.overlay / "wire.py", "keep this")
        self.assertIn("different file", self.invoke("worker", ok=False))
        self.assertEqual((self.overlay / "wire.py").read_text(), "keep this")
        self.assertEqual((self.home / "calls").read_text(), "worker\n")

    def test_unrelated_overlay_stops_before_runtime(self):
        write(self.overlay / "existing.txt", "keep this")
        self.invoke("worker", ok=False)
        self.assertFalse(self.base.exists())
        self.assertEqual((self.overlay / "existing.txt").read_text(), "keep this")


if __name__ == "__main__":
    unittest.main()
