#!/usr/bin/env bash
# Install OpenCode 2 and point it at the local Muse Glimmer server.
#   ./scripts/setup-opencode.sh [base-url]     default http://127.0.0.1:8090/v1; from another
#                                              machine on the LAN use http://192.168.1.32:8090/v1
# Skills and global rules come from ~/git/envyx/install.sh, which this runs when it is present.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
URL="${1:-http://127.0.0.1:8090/v1}"
DEST="$HOME/.config/opencode/opencode.jsonc"
export PATH="$HOME/.bun/bin:$PATH"

command -v opencode >/dev/null || bun install -g --trust @opencode/cli
mkdir -p "$(dirname "$DEST")"
new=$(sed "s#http://127.0.0.1:8090/v1#$URL#" config/opencode/opencode.jsonc)
if [[ -f "$DEST" && "$(cat "$DEST")" != "$new" ]]; then
  cp -p "$DEST" "$DEST.bak-$(date +%Y%m%d-%H%M%S)"; echo "kept your old config as $DEST.bak-*"
fi
printf '%s\n' "$new" > "$DEST"
[[ -x "$HOME/git/envyx/install.sh" || -f "$HOME/git/envyx/install.sh" ]] && bash "$HOME/git/envyx/install.sh"

curl -sf -m 5 "$URL/models" >/dev/null || echo "warning: no answer from $URL" >&2
echo "models OpenCode can use here (should be only glimmer/...):"; opencode models --standalone
