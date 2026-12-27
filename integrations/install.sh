#!/bin/bash
# Called by setup.sh after it verifies the source checksums. macOS Bash 3.2.
set -euo pipefail
umask 077
fail() { printf 'Setup stopped. %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null || fail "Missing $1. See integrations/README.md."; }
[[ $(uname -s) == Darwin && $(uname -m) == arm64 ]] || fail 'Use a native Apple silicon terminal.'
[[ $EUID != 0 && ${HOME:-} == /* && $HOME != / ]] || fail 'Run as a normal user with an absolute home directory.'
project=$1
mode=${2:-install}
case "$project" in omlx|exo) ;; *) exit 2 ;; esac
case "$mode" in install|--source-only|--check) ;; *) exit 2 ;; esac
read -r base revision tree extra < "integrations/$project.pin"
[[ -z $extra ]] || fail 'Unexpected revision information.'
for id in "$base" "$revision" "$tree"; do
    [[ $id =~ ^[0-9a-f]{40}$ ]] || fail 'Invalid source revision.'
done
patch="$PWD/integrations/$project.patch"
parent="$HOME/Applications/NemoSplit-Forks"
dest="$parent/$project-${revision:0:12}"
printf '%s %s\nDestination: %s\n' "$project" "$revision" "$dest"
need git
if [[ $mode != --source-only ]]; then
    need uv
    if [[ $project == exo ]]; then
        for tool in cargo rustc node npm xcrun; do need "$tool"; done
        xcrun -f metal >/dev/null || fail 'The Xcode Metal toolchain is required.'
        node -e 'const [a,b]=process.versions.node.split(".").map(Number);process.exit(a>22 || (a===22 && b>=13) ? 0 : 1)' || fail 'Use Node 22.13 or newer.'
    fi
fi
[[ ! -L $parent && ! -L $dest ]] || fail 'Refusing a linked install folder.'
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE UV_PROJECT_ENVIRONMENT UV_PROJECT UV_WORKING_DIR
if [[ ! -e $dest ]]; then
    if [[ $mode == --check ]]; then
        echo 'Prerequisites found. Source has not been installed.'
        exit 0
    fi
    mkdir -p "$parent"
    mkdir "$dest"
    git init -q "$dest"
    git -C "$dest" fetch --no-tags --depth=1 "https://github.com/irradiate-cyber/$project.git" "$revision"
    [[ $(git -C "$dest" rev-parse FETCH_HEAD) == "$revision" ]] || fail 'Unexpected fetched revision.'
    git -C "$dest" checkout -q --detach "$revision"
fi
cd -P -- "$dest"
[[ -d .git && ! -L .git && $(git rev-parse HEAD) == "$revision" && $(git rev-parse 'HEAD^{tree}') == "$tree" ]] || fail 'Different or incomplete checkout. Move it aside first.'
changes=$(git --no-optional-locks status --porcelain --untracked-files=normal)
[[ -z $changes ]] || fail 'Existing checkout has edits. Move it aside first.'
git apply --reverse --check "$patch" || fail 'Bundled patch does not match the checkout.'
echo 'Source and bundled changes verified.'
[[ $mode == install ]] || exit 0

# Leave partial builds intact for diagnosis. Never sync into an existing environment.
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
marker=.git/nemosplit-installed
[[ ! -L .venv && ! -L $marker ]] || fail 'Refusing a linked environment.'
if [[ ! -e $marker ]]; then
    [[ ! -e .venv && ! -e dashboard/node_modules && ! -e dashboard/build ]] || fail 'A build already exists. Move this checkout aside before retrying.'
    if [[ $project == exo ]]; then
        (cd dashboard && npm ci --include=dev --no-audit --no-fund && npm run build)
        [[ -s dashboard/build/index.html ]] || fail 'Dashboard build incomplete.'
        uv sync --locked --extra mlx --python 3.13 --no-dev
    else
        OMLX_WITH_CUSTOM_KERNEL=0 uv sync --extra cluster --python 3.12 --no-dev
    fi
fi
[[ -x .venv/bin/$project ]] || fail 'Missing CLI. Move this checkout aside before retrying.'
if [[ $project == exo ]]; then
    [[ -s dashboard/build/index.html ]] || fail 'Missing dashboard.'
    EXO_HOME="$PWD/.venv/exo-home" .venv/bin/python -IB -c 'import exo_rs, mlx.core as mx; from exo.worker.engines.mlx.models.registry import pipeline_loader_for; assert mx.metal.is_available() and pipeline_loader_for("mistral_large5") is not None'
else
    .venv/bin/python -IB -c '
from importlib.metadata import version
import zeroconf, mlx.core as mx
from omlx.cluster.nano_residency import apply_input_residency
from omlx.cluster.performance import ExecutionSettings
from omlx.patches.mistral_large5.nano_prefix import NanoPrefixCache
from omlx.patches.mistral_large5.pipeline import load_pipeline_stage
from omlx_web.routes import templates

installed = version("mlx")
if installed != "0.33.0":
    raise SystemExit(f"Expected MLX 0.33.0 for this oMLX revision, found {installed}")
assert mx.metal.is_available() and callable(load_pipeline_stage)
settings = ExecutionSettings(nano_prediction=True, nano_draft_4bit=True,
                             nano_input_residency=True, nano_cache_only=True,
                             nano_reuse_first=True,
                             nano_prefix_tokens=128, nano_prefix_sha256="0" * 64,
                             nano_cache_mib=512)
assert settings.nano_session and callable(NanoPrefixCache) and callable(apply_input_residency)
restored = ExecutionSettings.from_dict(settings.to_dict())
if restored != settings:
    raise SystemExit("oMLX prediction settings failed to round-trip")
panel = templates.get_template("dashboard/_cluster.html").render()
for control in ("prediction", "draft_4bit", "input_residency", "cache_only",
                "reuse_first", "prefix-save", "cache_mib", "cache_ttl_s", "reserve_mib"):
    if f"cluster-nano-{control}-active" not in panel:
        raise SystemExit(f"Missing oMLX dashboard control: {control}")
'
fi
printf '%s\n' "$revision" > "$marker"
printf 'Installed. No services started. Inspect the CLI with\n  "%s/.venv/bin/%s" --help\n' "$PWD" "$project"
