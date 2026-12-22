#!/usr/bin/env bash
# Install Muse Glimmer 1.5 as a boot-persistent systemd service pair.
#
#   sudo ./scripts/install-muse-service.sh            # install + enable + start
#   sudo ./scripts/install-muse-service.sh --no-start # install + enable only
#
# This is the ONLY step that needs root. It also disables the three enabled units
# that would otherwise race us for the GPUs on the next boot -- see below.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
USER_HOME="/home/matilda"
CONF="$USER_HOME/muse-glimmer.conf"
START=1
[[ "${1:-}" == "--no-start" ]] && START=0

[[ $EUID -eq 0 ]] || { echo "must run as root (sudo $0)" >&2; exit 1; }

# 1. Config -----------------------------------------------------------------
if [[ ! -f "$CONF" ]]; then
  install -o matilda -g matilda -m 0644 "$REPO/config/muse-glimmer.conf.template" "$CONF"
  echo "installed $CONF"
else
  echo "kept existing $CONF (template: $REPO/config/muse-glimmer.conf.template)"
fi

# 2. Units ------------------------------------------------------------------
for u in muse-glimmer.service muse-monitor.service; do
  install -m 0644 "$REPO/services/$u" "/etc/systemd/system/$u"
  echo "installed /etc/systemd/system/$u"
done
systemctl daemon-reload

# 3. Stand down the superseded stacks ---------------------------------------
# All three were enabled but had never actually run since the box last booted
# (uptime 154 days), so the conflict was latent. On the next boot:
#   llama-server.service   -> Qwen3.6 turboquant on GPU 0 :8080, fights for VRAM
#   qwen38-vision.service  -> Qwen3.8 vision on GPU 1
#   llama-server-watchdog  -> `pkill -9 -x llama-server`, which matches OUR
#                             process too; SIGKILL here leaks VRAM that WSL2
#                             cannot reclaim without `wsl --shutdown`.
# Disabled, not deleted: the unit files stay as the documented rollback path.
# NOTE: `systemctl mask` cannot be used here -- these units' real files live at
# /etc/systemd/system/<unit>, which is the exact path a mask symlink would need,
# so mask fails with "File ... already exists". `disable` is what prevents the
# boot race, and muse-glimmer.service also declares Conflicts= for the two
# servers, so neither can co-run with us even if started by hand.
for u in llama-server.service qwen38-vision.service llama-server-watchdog.timer; do
  state="$(systemctl is-enabled "$u" 2>/dev/null || true)"
  if [[ "$state" == "enabled" ]]; then
    systemctl disable --now "$u" >/dev/null 2>&1 || true
  fi
  state="$(systemctl is-enabled "$u" 2>/dev/null || true)"
  if [[ "$state" == "enabled" ]]; then
    echo "WARNING: $u is STILL enabled and will race for the GPU at boot!" >&2
  else
    echo "disabled $u ($state)  [roll back: systemctl enable --now $u]"
  fi
done

# 4. Enable ------------------------------------------------------------------
systemctl enable muse-glimmer.service muse-monitor.service >/dev/null
echo "enabled muse-glimmer + muse-monitor at boot"

if (( START )); then
  echo "starting (model load + readycheck takes ~60s)..."
  systemctl restart muse-glimmer.service
  systemctl restart muse-monitor.service
fi
systemctl --no-pager --lines=0 status muse-glimmer muse-monitor 2>&1 | grep -E "^.|Active:" | head -20 || true
