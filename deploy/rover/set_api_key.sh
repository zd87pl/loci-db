#!/usr/bin/env bash
# Store ANTHROPIC_API_KEY on the rover's Pi (~/loci-rover/secrets.env, mode 600) and restart.
# The key is read without echo and sent over ssh stdin; it never lands on the Mac's disk.
#   deploy/rover/set_api_key.sh [user@host]
set -euo pipefail
PI_HOST="${1:-${PI_HOST:-ziggy@loci-pi.local}}"
read -rsp "Anthropic API key (input hidden): " KEY; echo
[ -n "$KEY" ] || { echo "empty - nothing saved"; exit 1; }
printf 'ANTHROPIC_API_KEY=%s\n' "$KEY" | ssh -o BatchMode=yes "$PI_HOST" \
  'umask 077; grep -v "^ANTHROPIC_API_KEY=" ~/loci-rover/secrets.env 2>/dev/null > ~/loci-rover/secrets.tmp; cat >> ~/loci-rover/secrets.tmp; mv ~/loci-rover/secrets.tmp ~/loci-rover/secrets.env; chmod 600 ~/loci-rover/secrets.env; systemctl --user restart loci-rover && echo "saved; rover restarted"'
unset KEY
