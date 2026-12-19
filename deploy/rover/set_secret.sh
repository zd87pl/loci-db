#!/usr/bin/env bash
# Store one secret on the rover's Pi (~/loci-rover/secrets.env, mode 600) and restart the rover.
# The value is read without echo and sent over ssh stdin; it never lands on the Mac's disk.
#   deploy/rover/set_secret.sh NAME [user@host]      e.g. ELEVENLABS_API_KEY, ANTHROPIC_API_KEY
set -euo pipefail
NAME="${1:?usage: set_secret.sh NAME [user@host]}"
case "$NAME" in *[!A-Z0-9_]*|"") echo "NAME must be like ELEVENLABS_API_KEY" >&2; exit 2 ;; esac
PI_HOST="${2:-${PI_HOST:-ziggy@loci-pi.local}}"
read -rsp "$NAME (input hidden): " VAL; echo
[ -n "$VAL" ] || { echo "empty - nothing saved"; exit 1; }
printf '%s=%s\n' "$NAME" "$VAL" | ssh -o BatchMode=yes "$PI_HOST" \
  "umask 077; grep -v '^$NAME=' ~/loci-rover/secrets.env 2>/dev/null > ~/loci-rover/secrets.tmp; cat >> ~/loci-rover/secrets.tmp; mv ~/loci-rover/secrets.tmp ~/loci-rover/secrets.env; chmod 600 ~/loci-rover/secrets.env; systemctl --user restart loci-rover && echo 'saved; rover restarted'"
unset VAL
