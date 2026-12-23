#!/bin/zsh -f
# Controller only. Run after installing the standard NemoSplit runtime.
set -eu
set -o pipefail
umask 077
die() { print -u2 -r -- "$1"; exit 1; }
[[ "$#" == 0 && "$EUID" != 0 && "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] ||
    die 'Run zsh -f setup.zsh as your normal user from an arm64 macOS Terminal.'
src=$(cd -P -- "$(dirname -- "$0")" && pwd -P)
ns="$HOME/Applications/NemoSplit"
py="$ns/venv/bin/python"
dest="$HOME/Applications/EXO-NemoLab"
[[ -x "$py" && -f "$ns/rank.txt" && "$(cat "$ns/rank.txt")" == 0 ]] ||
    die 'Install the NemoSplit controller runtime first.'
[[ ! -e "$dest" && ! -L "$dest" ]] || die "Leaving existing $dest unchanged. If an earlier setup stopped, move it aside and retry."
unset PYTHONHOME PYTHONPATH PYTHONOPTIMIZE VIRTUAL_ENV UV_INDEX UV_INDEX_URL UV_EXTRA_INDEX_URL \
    UV_FIND_LINKS UV_DEFAULT_INDEX UV_INSECURE_HOST UV_CONSTRAINT UV_OVERRIDE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd -- "$src"
/usr/bin/shasum -a 256 -c SHA256SUMS
"$py" -IsB apply_lab.py --check-runtime
mkdir -m 700 "$dest"
stopped() {
    print -u2 -r -- "Setup stopped. $dest is incomplete. Move it aside before retrying."
    print -u2 -r -- "  mv \"$dest\" \"$dest.old-\$(date +%Y%m%d-%H%M%S)\""
}
trap stopped EXIT
cd -- "$dest"
rev=fd707de30b42db4211d15da96b9052e1dc280ed1
/usr/bin/curl -q -fsSL --proto '=https' --proto-redir '=https' --retry 2 --max-time 150 \
    "https://codeload.github.com/exo-explore/exo/tar.gz/$rev" -o upstream.tar.gz
"$py" -IsB "$src/apply_lab.py"
/usr/bin/curl -q -fsSL --proto '=https' --proto-redir '=https' --retry 2 --max-time 120 \
    https://github.com/astral-sh/uv/releases/download/0.14.0/uv-aarch64-apple-darwin.tar.gz -o uv.tar.gz
echo "9f29a3f22aff771cb5695eb5e3f77e359177e6d09ea0278b0aa3928ec6b63fb1  uv.tar.gz" | /usr/bin/shasum -a 256 -c -
/usr/bin/tar -xzf uv.tar.gz --strip-components=1 uv-aarch64-apple-darwin/uv
./uv --no-config --no-cache pip install --python "$py" --target ./deps \
    --default-index https://pypi.org/simple --only-binary :all: --no-deps -r "$src/requirements.txt"
"$py" -B -s nemo_local.py --check
rm upstream.tar.gz uv.tar.gz uv
trap - EXIT
print -r -- "Lab installed at $dest. Start the worker first, then run $dest/Start-EXO-Nemo.command"
