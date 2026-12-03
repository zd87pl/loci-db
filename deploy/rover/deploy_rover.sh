#!/usr/bin/env bash
# Ship this checkout to the rover's Pi and (re)start the loci-rover user unit.
#
#   deploy/rover/deploy_rover.sh [--install] [--no-restart] [--logs] [--host user@host]
#
#   --install     also (re)write ~/loci-rover/env (handheld env + deploy/rover/rover.env),
#                 rooms.json (only if missing) and the systemd user unit (enabled at boot)
#   --no-restart  copy only
#   --logs        follow the unit's journal afterwards
#   --host        default ziggy@loci-pi.local (env PI_HOST)
#
# Layout on the Pi: /home/ziggy/loci-rover/{src,env,rooms.json,data}; the venv and models are
# shared with the handheld (/home/ziggy/loci-handheld/{.venv,models}).  Code goes over tar+ssh
# (macOS openrsync crawls on this tree); src is replaced atomically.
set -euo pipefail
PI_HOST="${PI_HOST:-ziggy@loci-pi.local}"
INSTALL=0; RESTART=1; LOGS=0
while [ $# -gt 0 ]; do
  case "$1" in
    --install) INSTALL=1 ;;
    --no-restart) RESTART=0 ;;
    --logs) LOGS=1 ;;
    --host) shift; PI_HOST="$1" ;;
    -h|--help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=10 "$PI_HOST")

echo "==> code -> $PI_HOST:~/loci-rover/src"
"${SSH[@]}" 'mkdir -p ~/loci-rover/data && rm -rf ~/loci-rover/src.new && mkdir -p ~/loci-rover/src.new'
# Extract into src.new and swap only when the extraction succeeded and the tree looks complete.
COPYFILE_DISABLE=1 tar --exclude='__pycache__' --exclude='*.pyc' --exclude='demo_spatial/.certs' \
  -czf - demo_spatial loci deploy pyproject.toml | "${SSH[@]}" 'set -e; cd ~/loci-rover
    tar xzf - -C src.new
    [ -f src.new/demo_spatial/app/main.py ] && [ -f src.new/demo_spatial/rover/source.py ] || { echo "incomplete copy, live src kept" >&2; exit 1; }
    rm -rf src.old; if [ -d src ]; then mv src src.old; fi; mv src.new src'

# LOCUS host code (pt_client + locus_bridge) from the LOCUS firmware repo, if it is on this Mac.
LOCUS_FW="${LOCUS_FW:-$HOME/code/locus-fw}"
if [ -f "$LOCUS_FW/host/pt_client.py" ]; then
  echo "==> LOCUS host code -> $PI_HOST:~/locus/host"
  ( cd "$LOCUS_FW" && COPYFILE_DISABLE=1 tar --no-mac-metadata --exclude='__pycache__' -czf - host ) \
    | "${SSH[@]}" 'set -e; mkdir -p ~/locus && rm -rf ~/locus/host.new && mkdir ~/locus/host.new && tar xzf - -C ~/locus/host.new --strip-components=1 && rm -rf ~/locus/host && mv ~/locus/host.new ~/locus/host'
else
  echo "==> no LOCUS repo at $LOCUS_FW (set LOCUS_FW): rover runs without LOCUS"
fi

if [ "$INSTALL" = 1 ]; then
  echo "==> env, rooms, unit"
  # Build the env locally, check it, then replace the Pi's copy atomically: a failed read of the
  # handheld env must never leave ~/loci-rover/env empty (it carries the cloud credentials).
  ENV_TMP="$(mktemp)"; trap 'rm -f "$ENV_TMP"' EXIT
  "${SSH[@]}" 'cat ~/loci-handheld/env' > "$ENV_TMP"
  grep -q '^LOCI_' "$ENV_TMP" || { echo "handheld env unreadable or empty; ~/loci-rover/env left as is" >&2; exit 1; }
  { echo; echo "# ---- deploy/rover/rover.env"; cat deploy/rover/rover.env; } >> "$ENV_TMP"
  "${SSH[@]}" 'umask 077; cat > ~/loci-rover/env.new && grep -q "^LOCI_DETECTION_SOURCE=rover" ~/loci-rover/env.new && mv ~/loci-rover/env.new ~/loci-rover/env' < "$ENV_TMP"
  "${SSH[@]}" '[ -f ~/loci-rover/rooms.json ] || cp ~/loci-rover/src/deploy/rover/rooms.json ~/loci-rover/rooms.json'
  "${SSH[@]}" 'mkdir -p ~/.config/systemd/user && cp ~/loci-rover/src/deploy/rover/loci-rover.user.service ~/.config/systemd/user/loci-rover.service && systemctl --user daemon-reload && systemctl --user enable loci-rover'
  "${SSH[@]}" 'loginctl show-user "$USER" -p Linger | grep -q yes || echo "NOTE: run once on the Pi: sudo loginctl enable-linger $USER  (user units only start at boot with linger)"'
  "${SSH[@]}" '~/loci-handheld/.venv/bin/python -c "import serial" 2>/dev/null || ~/loci-handheld/.venv/bin/pip install -q pyserial'
fi

if [ "$RESTART" = 1 ]; then
  echo "==> restart loci-rover"
  "${SSH[@]}" 'systemctl --user restart loci-rover && sleep 2 && systemctl --user --no-pager --lines=0 status loci-rover | head -3'
fi
[ "$LOGS" = 1 ] && exec "${SSH[@]}" 'journalctl --user -u loci-rover -f -n 50'
exit 0
