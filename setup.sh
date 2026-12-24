#!/bin/bash
# macOS 3.2-compatible wrapper. The installed runtime stays in its final location.
set -euo pipefail
umask 077

fail() { printf 'Setup stopped. %s\n' "$*" >&2; exit 1; }
# Print the command rather than moving anything. The folder may hold results or edits.
aside() {
    printf 'Nothing was deleted. Move the folder aside, then run setup again.\n'
    printf '  mv "%s" "%s.old-$(date +%%Y%%m%%d-%%H%%M%%S)"' "$1" "$1"
}
usage() {
    printf '%s\n' 'Usage: bash setup.sh worker|controller [--check]' \
        '       bash setup.sh controller --with-exo-lab'
}
case "${1:-}" in
    worker) rank=1; launcher=Start-Worker.command ;;
    controller) rank=0; launcher=Ask-Controller.command ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
role=$1
option=${2:-}
[[ $# == 1 || ( $# == 2 && ( $option == --check ||
    ( $role == controller && $option == --with-exo-lab ) ) ) ]] || { usage >&2; exit 2; }
[[ $(uname -s) == Darwin && $(uname -m) == arm64 ]] || fail 'Use a native Apple silicon terminal.'
[[ $EUID != 0 && ${HOME:-} == /* && $HOME != / ]] || fail 'Run as a normal user with an absolute home directory.'
unset CDPATH PYTHONHOME PYTHONPATH VIRTUAL_ENV
cd -P -- "$(dirname -- "$0")"

runtime="$HOME/Applications/NemoSplit"
overlay="$HOME/Applications/NemoRDMA"
lab="$HOME/Applications/EXO-NemoLab"
python="$runtime/venv/bin/python"
model="$HOME/.lmstudio/models/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp"
modules=(runner/{benchmark,compare,compare_long,fabric,launch,long20,split,weights,wire}.py)

# Require a manifest entry for every file used. Ignore extra local Python files.
sources=(runtime/{setup.zsh,requirements.txt,split.py,weights.py,wire.py} "${modules[@]}")
# The Lab has its own copy of the runtime. Checking the main runtime alone
# can leave a new worker talking to an older controller after an upgrade.
lab_matches() {
    local src file
    [[ ! -L $lab/backend ]] || return 1
    while IFS= read -r src; do
        case "$src" in
            runtime/split.py|runtime/weights.py|runtime/wire.py) file="$lab/backend/${src##*/}" ;;
            extras/exo-lab/files/test_*|extras/exo-lab/files/offline_test.py) continue ;;
            extras/exo-lab/files/*) file="$lab/${src#extras/exo-lab/files/}" ;;
            *) continue ;;
        esac
        [[ -f $file && ! -L $file ]] && cmp -s "$src" "$file" || return 1
    done <<< "$manifest"
}

# The lab installer removes its downloads only after its final check passes.
lab_state() {
    if [[ ! -e $lab && ! -L $lab ]]; then
        echo absent
    elif [[ -L $lab || ! -x $lab/Start-EXO-Nemo.command || ! -d $lab/deps ||
            -e $lab/upstream.tar.gz || -e $lab/uv.tar.gz || -e $lab/uv ]]; then
        echo incomplete
    elif lab_matches; then
        echo ready
    else
        echo stale
    fi
}
if [[ $option == --with-exo-lab ]]; then
    sources+=(extras/exo-lab/setup.zsh)
fi
manifest=$(awk 'length($1)==64 && $1 ~ /^[0-9a-f]+$/ && substr($0,65,2)=="  " { print substr($0,67) }' SHA256SUMS)
for src in "${sources[@]}"; do
    [[ -f $src && ! -L $src ]] || fail "Missing regular source file $src"
    [[ $'\n'$manifest$'\n' == *$'\n'"$src"$'\n'* ]] || fail "Missing checksum for $src"
done
shasum -a 256 -c SHA256SUMS || fail 'Checksum mismatch. Check your checkout.'
if [[ $role == controller ]]; then
    state=$(lab_state)
    if [[ $state == incomplete || $state == stale ]]; then
        message="EXO NemoLab in $lab is $state. $(aside "$lab")"
        message+=$'\nTo reinstall it, run bash setup.sh controller --with-exo-lab'
        if [[ $option == --with-exo-lab ]]; then fail "$message"; fi
        printf 'Warning. %s\n' "$message"
    elif [[ $state == ready && $option == --with-exo-lab ]]; then
        fail "EXO NemoLab is already in $lab. Run bash setup.sh controller without the add-on."
    fi
fi
[[ -d $model ]] || fail "Download the full checkpoint first. Expected $model"
model=$(cd -P -- "$model" && pwd -P)
for f in config.json tokenizer.json model.safetensors.index.json; do
    [[ -f $model/$f && -r $model/$f ]] || fail "Missing $model/$f"
done
# An interrupted download can leave gaps. Catch them before installing anything.
index="$model/model.safetensors.index.json"
shards=$(grep -o '"[^"/]*\.safetensors"' "$index" | tr -d '"' | sort -u || true)
[[ -n $shards ]] || fail "No weight files listed in $index"
count=0 absent=0 bytes=0
while IFS= read -r f; do
    count=$((count + 1))
    if [[ -s $model/$f ]]; then
        bytes=$((bytes + $(wc -c < "$model/$f")))
    else
        absent=$((absent + 1))
    fi
done <<< "$shards"
[[ $absent == 0 ]] || fail "Incomplete model. $absent of $count weight files are missing from $model. Run the README download command again."
total=$(grep -o '"total_size"[^0-9]*[0-9]*' "$index" | grep -o '[0-9]*$' || true)
[[ -z $total || $bytes -ge $total ]] ||
    fail "Incomplete model. Found $bytes of $total bytes in $model. Run the README download command again."

for dir in "$HOME/Applications" "$runtime" "$overlay"; do
    [[ ! -L $dir && ( ! -e $dir || -d $dir ) ]] || fail "Inspect the existing path $dir"
done
check_files() {
    local target=$1 src file
    shift
    for src in "$@"; do
        file="$target/${src##*/}"
        [[ -f $file && ! -L $file ]] && cmp -s "$src" "$file" ||
            fail "Missing or different file $file. $(aside "$target")"
    done
}
check_runtime() {
    [[ ! -e $runtime/.setup && -x $python &&
       -f $runtime/rank.txt && -f $runtime/model-dir.txt ]] ||
        fail "Incomplete or different installation in $runtime. $(aside "$runtime")"
    [[ $(cat "$runtime/rank.txt") == "$rank" ]] || fail 'Installed role differs. Check worker or controller.'
    [[ -x $runtime/$launcher ]] || fail "Incomplete installation. Missing $launcher."
    [[ $(cat "$runtime/model-dir.txt") == "$model" ]] || fail 'Installed checkpoint path differs.'
    check_files "$runtime" runtime/{split,weights,wire}.py
}

# Check both destinations before creating anything. Exclusive mkdir prevents replacement.
if [[ -d $overlay ]]; then check_files "$overlay" "${modules[@]}"; fi
if [[ -d $runtime ]]; then
    check_runtime
elif [[ $option != --check ]]; then
    printf 'Installing the isolated %s runtime. This downloads its dependencies.\n' "$role"
    zsh -f runtime/setup.zsh "$role"
    check_runtime
fi
if [[ ! -d $overlay && $option != --check ]]; then
    mkdir -m 700 "$overlay"
    cp "${modules[@]}" "$overlay/"
    check_files "$overlay" "${modules[@]}"
fi
if [[ $option == --with-exo-lab ]]; then
    printf 'Installing the optional EXO lab on this controller.\n'
    zsh -f "$PWD/extras/exo-lab/setup.zsh"
fi

printf '%s (rank %s)\n' "$role" "$rank"
if [[ $option == --check ]]; then
    printf 'Local file checks only. No install or network changes.\n'
    if [[ ! -d $runtime || ! -d $overlay ]]; then
        printf 'To install, run bash setup.sh %s\n' "$role"
    fi
fi
bridge=$(ipconfig getifaddr bridge0 2>/dev/null || true)
if [[ $bridge != 169.254.* ]]; then
    printf 'Check the cable and Thunderbolt Bridge. Each Mac needs its own 169.254.x.x address.\n'
    exit 0
fi
printf 'Give the other Mac this bridge0 address: %s\n' "$bridge"
if [[ ! -d $runtime || ! -d $overlay ]]; then exit 0; fi
if status=$("$python" -Bs "$overlay/launch.py" check 2>&1); then
    printf '%s\n' "$status"
else
    printf 'Local RDMA check failed. %s\nTCP can still use the bridge. See README step 3.\n' "${status##*$'\n'}"
fi
printf 'For the TCP link test, start the worker first. Replace PEER with the other bridge address.\n'
printf 'cd "$HOME/Applications/NemoRDMA"\n../NemoSplit/venv/bin/python -Bsu launch.py link %s PEER tcp\n' "$rank"
printf 'Follow README steps 3–6 for the full comparison.\n'
