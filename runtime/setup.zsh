#!/bin/zsh
# Fresh install for one Mac. Run from Terminal with zsh -f setup.zsh worker
# or zsh -f setup.zsh controller. A second argument overrides the model path.
set -eu
set -o pipefail
umask 077

die() {
    printf '%s\n' "$*" >&2
    exit 1
}

case "${1:-}" in
    controller) rank=0; launcher=Ask-Controller.command ;;
    worker) rank=1; launcher=Start-Worker.command ;;
    *) die 'Usage: zsh -f setup.zsh {worker|controller} [existing-model-directory]' ;;
esac
[[ $# -le 2 ]] || die 'Expected a role and optionally one model directory.'
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] ||
    die 'Use a native arm64 terminal on an Apple silicon Mac.'
[[ "$EUID" != 0 ]] || die 'Run as your normal user, without sudo.'
[[ "$HOME" == /* && "$HOME" != / ]] || die 'An absolute home directory is required.'
src=$(cd -P -- "$(dirname -- "$0")" && pwd -P)
dest="$HOME/Applications/NemoSplit"
[[ ! -e "$dest" && ! -L "$dest" ]] ||
    die "Already present. Leaving $dest unchanged."
for f in split.py weights.py wire.py; do
    [[ -f "$src/$f" && ! -L "$src/$f" ]] || die "Missing regular source file $f"
done
model="${2:-$HOME/.lmstudio/models/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp}"
[[ -d "$model" ]] || die "Point setup to your existing local oQ4e directory. Missing $model"
model=$(cd -P -- "$model" && pwd -P)
[[ "$model" != *$'\n'* ]] || die 'The model path cannot contain a newline.'
for f in config.json model.safetensors.index.json tokenizer.json; do
    [[ -r "$model/$f" ]] || die "Missing local model file $f"
done

if [[ ! -d "$HOME/Applications" ]]; then
    mkdir "$HOME/Applications"
fi
mkdir -m 700 "$dest" || die "Cannot create $dest exclusively."
stopped() {
    printf 'Setup stopped. %s is incomplete. Move it aside before retrying.\n' "$dest" >&2
    printf '  mv "%s" "%s.old-$(date +%%Y%%m%%d-%%H%%M%%S)"\n' "$dest" "$dest" >&2
}
trap stopped EXIT
cd -- "$dest"
mkdir .setup
cp "$src/split.py" "$src/weights.py" "$src/wire.py" .
printf '%s\n' "$model" > model-dir.txt
printf '%s\n' "$rank" > rank.txt

fetch_archive() {
    local url_file="$1" local_file="$2" expected="$3"
    /usr/bin/curl -q --fail --location --silent --show-error --proto '=https' \
        --proto-redir '=https' --retry 2 --connect-timeout 20 --max-time 300 \
        "$url_file" --output "$local_file"
    printf '%s  %s\n' "$expected" "$local_file" | /usr/bin/shasum -a 256 -c - ||
        die 'Archive checksum mismatch. Stopping before extraction.'
}

fetch_archive 'https://github.com/astral-sh/uv/releases/download/0.14.0/uv-aarch64-apple-darwin.tar.gz' \
    .setup/uv.tar.gz 9f29a3f22aff771cb5695eb5e3f77e359177e6d09ea0278b0aa3928ec6b63fb1
/usr/bin/tar -xzf .setup/uv.tar.gz -C .setup --strip-components=1 uv-aarch64-apple-darwin/uv
uv_bin="$dest/.setup/uv"
[[ "$("$uv_bin" --version)" == 'uv 0.14.0 '* ]] || die 'Unexpected uv binary version.'

# Use the same private paths at install and run time so interpreter links stay valid.
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV UV_INDEX UV_INDEX_URL UV_EXTRA_INDEX_URL \
    UV_FIND_LINKS UV_DEFAULT_INDEX UV_INSECURE_HOST UV_PYTHON_INSTALL_MIRROR \
    UV_PYTHON_DOWNLOADS_JSON_URL UV_CONSTRAINT UV_OVERRIDE
export UV_PYTHON_INSTALL_DIR="$dest/python" UV_PYTHON_BIN_DIR="$dest/python-bin"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$uv_bin" --no-config --no-cache venv --no-project --managed-python --python 3.12.16 "$dest/venv"
py="$dest/venv/bin/python"
"$py" - "$model" "$rank" <<'PY'
from pathlib import Path
import sys
from weights import Plan
p = Plan(Path(sys.argv[1]), int(sys.argv[2]))
if not (53.27e9 < p.total_bytes < 53.30e9 and 26.62e9 < p.nbytes < 26.66e9):
    raise ValueError("Expected the exact NemoChonk Nano oQ4e checkpoint")
print(f"Rank {p.rank} owns {p.nbytes:,} text bytes. Layout {p.digest[:20]}")
PY

revision=9e7ef0703f902d0bbcdd5e61f707aef590cc9359
fetch_archive "https://codeload.github.com/jundot/omlx/tar.gz/$revision" \
    .setup/omlx.tar.gz 9a88fe968d098fed7494cf6a7163098bd17d1f7bffbf53768f5a97742b9a31ab
/usr/bin/tar -xzf .setup/omlx.tar.gz --strip-components=1 \
    "omlx-$revision/omlx" "omlx-$revision/LICENSE" "omlx-$revision/NOTICE"
mv LICENSE oMLX-LICENSE
mv NOTICE oMLX-NOTICE

# These core package versions match the measured Macs. An optional exact freeze
# takes precedence over resolving remaining dependencies from a dated snapshot.
if [[ -e "$src/requirements.txt" ]]; then
    [[ -f "$src/requirements.txt" && ! -L "$src/requirements.txt" ]] ||
        die 'requirements.txt must be a regular file.'
    "$py" - "$src/requirements.txt" <<'PY'
from pathlib import Path
import re, sys
lines = Path(sys.argv[1]).read_text(encoding="utf-8-sig").splitlines()
if not lines or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*==[A-Za-z0-9][A-Za-z0-9._+-]*", s)
                    for s in lines if s.strip()):
    raise ValueError("Expected package==version entries only")
PY
    set -- -r "$src/requirements.txt"
else
    set -- --exclude-newer 2026-12-23T06:25:00Z 'numpy<2.4' 'mistral-common>=1.10' \
        rich psutil protobuf tiktoken sentencepiece jinja2
fi
"$uv_bin" --no-config --no-cache pip install --python "$py" --only-binary :all: \
    --default-index https://pypi.org/simple 'mlx==0.32.5' 'mlx-lm==0.32.2' \
    'mlx-vlm==0.8.6' 'mlx-audio==0.6.13' 'transformers==5.25.1' "$@"
"$uv_bin" --no-config --no-cache pip freeze --python "$py" > requirements.txt
"$py" - "$model" "$rank" <<'PY'
from pathlib import Path
import sys
import omlx
import mlx.core as mx
from omlx.patches.mistral_large5.language import MistralLarge5DecoderLayer
from omlx.patches.mistral_large5.processing import load_tokenizer
if omlx.__version__ != "0.8.8" or mx.__version__ != "0.32.5" or mx.default_device() != mx.gpu:
    raise RuntimeError("Unexpected decoder version or Metal device")
if sys.argv[2] == "0":
    load_tokenizer(Path(sys.argv[1]), trust_remote_code=False)
print("Decoder imports and Metal device verified. No weights loaded.")
PY

cat > "$launcher" <<'LAUNCH'
#!/bin/zsh -f
set -eu
cd -- "$HOME/Applications/NemoSplit"
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
IFS= read -r rank < rank.txt
IFS= read -r model < model-dir.txt
local_ip=$(/usr/sbin/ipconfig getifaddr bridge0) || {
    printf '%s\n' 'No IPv4 address on bridge0. Check the direct cable and Thunderbolt Bridge.' >&2
    exit 1
}
printf 'Local Thunderbolt address %s\n' "$local_ip"
peer_ip="${1:-}"
if [[ -z "$peer_ip" ]]; then
    printf 'Other Mac bridge0 address > '
    IFS= read -r peer_ip
fi
if [[ "${NEMO_MODE:-run}" == probe ]]; then
    exec ./venv/bin/python -u split.py "$rank" "$local_ip" "$peer_ip" --model "$model" --probe
fi
set -- --run --interactive --tokens 2048 --prefill "${NEMO_PREFILL:-serial}"
if [[ -n "${NEMO_CONTEXT:-}" ]]; then
    set -- "$@" --context "$NEMO_CONTEXT"
fi
exec ./venv/bin/python -u split.py "$rank" "$local_ip" "$peer_ip" --model "$model" "$@"
LAUNCH
chmod 700 "$launcher"
rm .setup/uv.tar.gz .setup/omlx.tar.gz .setup/uv
rmdir .setup
trap - EXIT
printf 'Installed %s/%s\n' "$dest" "$launcher"
printf '%s\n' 'Start the worker first. Installation did not start a network listener.'
