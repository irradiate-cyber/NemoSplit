"""Run the fork installer against two disposable Git repositories, fully offline."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
BASH = (Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe"
        if os.name == "nt" else Path("/bin/bash"))
FORKS = ("omlx", "exo")
SOURCES = ("setup.sh", "integrations/install.sh",
           "integrations/omlx.pin", "integrations/omlx.patch",
           "integrations/exo.pin", "integrations/exo.patch")


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf8", newline="\n")
    path.chmod(0o700)


def git_env(home):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("GIT_") and k not in {"BASH_ENV", "CDPATH", "ENV"}}
    env.update(HOME=str(home), GIT_ALLOW_PROTOCOL="file", GIT_TERMINAL_PROMPT="0",
               GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=str(home / "no-git-config"),
               GIT_AUTHOR_NAME="Fixture", GIT_AUTHOR_EMAIL="test@example.invalid",
               GIT_COMMITTER_NAME="Fixture", GIT_COMMITTER_EMAIL="test@example.invalid",
               GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="core.autocrlf",
               GIT_CONFIG_VALUE_0="false")
    return env


def git(repo, env, *args):
    return subprocess.run(["git", *args], cwd=repo, env=env, check=True,
                          capture_output=True, timeout=20).stdout


def history(repo, name):
    """Use Git plumbing so no user configuration or hooks supply fixture data."""
    repo.mkdir(parents=True)
    env = git_env(repo.parent)
    git(repo, env, "init", "-q", "-b", "main")
    write(repo / ".gitignore", ".venv/\ndashboard/node_modules/\ndashboard/build/\n")
    write(repo / "pyproject.toml", f'[project]\nname = "{name}"\nversion = "1.0"\n')
    write(repo / "uv.lock", "# fixture\n")
    if name == "exo":
        write(repo / "dashboard/package.json", "{}\n")
        write(repo / "dashboard/package-lock.json", "{}\n")
    write(repo / "source.txt", "original\n")
    git(repo, env, "add", ".")
    before = git(repo, env, "write-tree").decode().strip()
    base = git(repo, env, "commit-tree", before, "-m", "Base").decode().strip()
    write(repo / "source.txt", f"{name} revision\n")
    (repo / "image.bin").write_bytes(b"\x00\xff" + name.encode())
    git(repo, env, "add", ".")
    tree = git(repo, env, "write-tree").decode().strip()
    head = git(repo, env, "commit-tree", tree, "-p", base, "-m", "Update").decode().strip()
    git(repo, env, "update-ref", "refs/heads/main", head)
    patch = git(repo, env, "diff", "--binary", "--full-index", base, head)
    return base, head, tree, patch


@unittest.skipUnless(BASH.is_file() and shutil.which("git"), "Requires Bash and Git")
class Integrations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory(prefix="NemoSplit sources ")
        cls.addClassCleanup(temp.cleanup)
        cls.repos = Path(temp.name)
        cls.revisions = {name: history(cls.repos / f"{name}.git", name) for name in FORKS}

    def setUp(self):
        temp = TemporaryDirectory(prefix="NemoSplit integrations ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.home = self.root / "test home"
        self.home.mkdir()
        self.env = git_env(self.home)
        self.env["GIT_CONFIG_COUNT"] = "3"
        (self.root / "integrations").mkdir()
        for src in SOURCES[:2]:
            shutil.copyfile(ROOT / src, self.root / src)
        for i, name in enumerate(FORKS, 1):
            base, head, tree, patch = self.revisions[name]
            write(self.root / f"integrations/{name}.pin", f"{base} {head} {tree}\n")
            (self.root / f"integrations/{name}.patch").write_bytes(patch)
            uri = (self.repos / f"{name}.git").as_uri()
            self.env[f"GIT_CONFIG_KEY_{i}"] = f"url.{uri}.insteadOf"
            self.env[f"GIT_CONFIG_VALUE_{i}"] = f"https://github.com/irradiate-cyber/{name}.git"
        self.manifest()
        write(self.root / "bin/uname", '#!/bin/bash\nif [[ $1 == -s ]]; then echo Darwin; else echo arm64; fi\n')
        if os.name == "nt":
            write(self.root / "bin/shasum", '#!/bin/bash\nshift 2\nexec sha256sum "$@"\n')
        for tool in ("uv", "npm", "node", "cargo", "rustc", "xcrun", "open", "curl"):
            write(self.root / "bin" / tool, r'''#!/bin/bash
set -eu
tool=$(basename "$0")
case "$tool ${1:-}" in
    "uv --version") echo 'uv 0.10.0'; exit 0 ;;
    "node --version"| "node -v") echo 'v24.0.0'; exit 0 ;;
    "node -e") [[ $2 == *process.versions.node* ]]; exit ;;
    "npm --version") echo '11.0.0'; exit 0 ;;
    "xcrun --find"|"xcrun -f") echo "$HOME/clang"; exit 0 ;;
    *" --version") echo "$tool 1.92.0"; exit 0 ;;
esac
echo "$tool $*" >> "$HOME/calls"
case "$tool ${1:-}" in
    "uv sync")
        [[ $UV_PROJECT_ENVIRONMENT == "$PWD/.venv" ]]
        case "$PWD" in
            */omlx-*) name=omlx; [[ ${OMLX_WITH_CUSTOM_KERNEL:-} == 0 ]] ;;
            */exo-*) name=exo; [[ -s dashboard/build/index.html ]] ;;
            *) exit 92 ;;
        esac
        mkdir -p .venv/bin
        printf '%s\n' '#!/bin/bash' 'touch "$HOME/started"; exit 98' > ".venv/bin/$name"
        cat > .venv/bin/python <<'END'
#!/bin/bash
[[ $1 == -IB && $2 == -c && $3 == *mx.metal.is_available* ]] || exit 95
if [[ $PWD == */omlx-* ]]; then
    [[ $3 == *nano_draft_4bit* && $3 == *NanoPrefixCache* && $3 == *dashboard/_cluster.html* ]] || exit 97
    [[ $3 == *'version("mlx")'* && $3 == *'0.33.0'* && $3 == *'ExecutionSettings.from_dict(settings.to_dict())'* ]] || exit 97
    for key in input_residency cache_only reuse_first; do
        [[ $3 == *"nano_$key=True"* && $3 == *"\"$key\""* ]] || exit 97
    done
fi
[[ -z ${FAIL_IMPORT:-} ]] || { echo 'Simulated import failure' >&2; exit 96; }
END
        chmod +x .venv/bin/*
        ;;
    "npm ci"|"npm install") mkdir -p node_modules ;;
    "npm run") [[ ${2:-} == build ]]; mkdir -p build; echo 'fixture' > build/index.html ;;
    *) exit 91 ;;
esac
''')

    def manifest(self, omit=None):
        lines = []
        for name in SOURCES:
            if name != omit:
                lines.append(f"{hashlib.sha256((self.root / name).read_bytes()).hexdigest()}  {name}\n")
        write(self.root / "SHA256SUMS", "".join(lines))

    def destination(self, name):
        return self.home / "Applications/NemoSplit-Forks" / f"{name}-{self.revisions[name][1][:12]}"

    def invoke(self, *args, error=None):
        cmd = 'export HOME="$PWD/test home" PATH="$PWD/bin:$PATH"; exec bash ./setup.sh "$@"'
        result = subprocess.run([str(BASH), "--noprofile", "--norc", "-c", cmd, "test", *args],
                                cwd=self.root, env=self.env, text=True, capture_output=True, timeout=35)
        output = result.stdout + result.stderr
        if error is None:
            self.assertEqual(result.returncode, 0, output)
        else:
            self.assertNotEqual(result.returncode, 0, output)
            self.assertIn(error, output)

    def home_state(self):
        return {(p.relative_to(self.home), p.stat().st_mtime_ns) for p in self.home.rglob("*")}

    def test_check_is_read_only_and_source_repeats(self):
        for name in FORKS:
            with self.subTest(name=name):
                dst = self.destination(name)
                before = self.home_state()
                self.invoke(name, "--check")
                self.assertEqual(self.home_state(), before)
                self.assertFalse(dst.exists())
                self.invoke(name, "--source-only")
                self.assertEqual((dst / "source.txt").read_text(), f"{name} revision\n")
                self.assertEqual((dst / "image.bin").read_bytes(), b"\x00\xff" + name.encode())
                self.assertEqual(git(dst, self.env, "rev-parse", "HEAD", "HEAD^{tree}").decode().split(),
                                 list(self.revisions[name][1:3]))
                # Force Git to recheck the content. Preflight must leave its index untouched.
                os.utime(dst / "source.txt", (946684800, 946684800))
                before = self.home_state()
                self.invoke(name, "--check")
                self.assertEqual(self.home_state(), before)
                self.invoke(name, "--source-only")
                self.assertFalse((dst / ".venv").exists())
                self.assertFalse((self.home / "calls").exists())

    def test_source_only_does_not_need_metal(self):
        write(self.root / "bin/xcrun", "#!/bin/bash\nexit 1\n")
        self.invoke("exo", "--check", error="Metal toolchain")
        self.invoke("exo", error="Metal toolchain")
        self.assertFalse(self.destination("exo").exists())
        self.invoke("exo", "--source-only")
        self.assertFalse((self.home / "calls").exists())

    def test_install_builds_once_and_does_not_launch(self):
        for name in FORKS:
            with self.subTest(name=name):
                self.invoke(name)
                dst = self.destination(name)
                self.assertEqual((dst / ".git/nemosplit-installed").read_text().strip(), self.revisions[name][1])
                calls = (self.home / "calls").read_text()
                self.assertIn("uv sync", calls)
                if name == "exo":
                    self.assertIn("npm ci", calls)
                    self.assertIn("npm run build", calls)
                    self.assertIn("--locked", calls)
                else:
                    self.assertIn("--extra cluster", calls)
                    self.assertIn("--python 3.12", calls)
                    self.assertNotIn("npm", calls)
                self.invoke(name)
                self.assertEqual((self.home / "calls").read_text(), calls)
                self.assertFalse((self.home / "started").exists())

    def test_failed_import_preserves_partial_environment(self):
        self.env["FAIL_IMPORT"] = "1"
        self.invoke("omlx", error="Simulated import failure")
        dst = self.destination("omlx")
        self.assertFalse((dst / ".git/nemosplit-installed").exists())
        file = dst / ".venv/my data"
        self.assertTrue(file.parent.is_dir())
        write(file, "keep this")
        del self.env["FAIL_IMPORT"]
        self.invoke("omlx", error="build already exists")
        self.assertEqual(file.read_text(), "keep this")
        self.assertEqual((self.home / "calls").read_text().count("uv sync"), 1)

    def test_wrong_tree_is_rejected_even_with_valid_manifest(self):
        base, head, _, _ = self.revisions["exo"]
        write(self.root / "integrations/exo.pin", f"{base} {head} {'0' * 40}\n")
        self.manifest()
        self.invoke("exo", "--source-only", error="incomplete checkout")
        self.assertFalse((self.home / "calls").exists())

    def test_corrupt_patch_is_rejected(self):
        write(self.root / "integrations/omlx.patch", "not a git patch\n")
        self.manifest()
        self.invoke("omlx", "--source-only", error="Bundled patch")
        self.assertFalse((self.home / "calls").exists())

    def test_checksum_and_missing_entry_stop_before_clone(self):
        patch = self.root / "integrations/exo.patch"
        patch.write_bytes(patch.read_bytes() + b"changed")
        self.invoke("exo", "--source-only", error="Checksum mismatch")
        patch.write_bytes(self.revisions["exo"][3])
        self.manifest(omit="integrations/exo.pin")
        self.invoke("exo", "--source-only", error="Missing checked file integrations/exo.pin")
        self.assertFalse(self.destination("exo").exists())

    def test_existing_edits_are_not_replaced(self):
        for name, path in (("omlx", "source.txt"), ("exo", "untracked.txt")):
            with self.subTest(path=path):
                self.invoke(name, "--source-only")
                file = self.destination(name) / path
                write(file, "my changes\n")
                for mode in ("--check", "--source-only"):
                    self.invoke(name, mode, error="checkout has edits")
                    self.assertEqual(file.read_text(), "my changes\n")

    def test_unrelated_destination_is_preserved(self):
        file = self.destination("exo") / "my notes.txt"
        write(file, "keep this")
        self.invoke("exo", "--source-only", error="incomplete checkout")
        self.assertEqual(file.read_text(), "keep this")
        self.assertEqual(list(file.parent.iterdir()), [file])

    def test_invalid_options(self):
        for args in (("omlx", "--force"), ("exo", "--source-only", "--check"),
                     ("omlx", "--with-exo-lab")):
            with self.subTest(args=args):
                self.invoke(*args, error="Usage:")
        self.assertFalse((self.home / "Applications").exists())
        self.assertFalse((self.home / "calls").exists())


if __name__ == "__main__":
    unittest.main()
