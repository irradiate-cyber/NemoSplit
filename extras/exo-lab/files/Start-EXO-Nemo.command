#!/bin/zsh -f
set -eu
umask 077
cd "$HOME/Applications/EXO-NemoLab"
unset PYTHONHOME PYTHONPATH PYTHONOPTIMIZE VIRTUAL_ENV
py="$HOME/Applications/NemoSplit/venv/bin/python"
MODE=--serve
if [[ "${1:-}" == --test || "${1:-}" == --serve ]]; then
    MODE="$1"
    shift
fi
[[ "$#" == 0 || ( "$MODE" == --serve && "${1:-}" == --bind ) ]] || {
    echo "Usage: Start-EXO-Nemo.command [--test | --bind IP --allow CLIENT_IP ...]" >&2
    exit 1
}
LOCAL=$(/usr/sbin/ipconfig getifaddr bridge0) || {
    echo "No IPv4 address on Thunderbolt Bridge." >&2
    exit 1
}
if /usr/sbin/lsof -nP -iTCP:52417 -sTCP:LISTEN >/dev/null; then
    echo "Port 52417 already in use" >&2
    exit 1
fi
echo "Controller on $LOCAL. Start the NemoSplit worker first."
read 'PEER?Worker bridge0 IPv4 address > '
exec "$py" -B -s -u nemo_local.py "$MODE" "$LOCAL" "${PEER:?}" "$@"
