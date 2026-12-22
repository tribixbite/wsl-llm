#!/usr/bin/env bash
# ExecStartPost for muse-glimmer.service.
#
# WHY THIS IS NOT A /health CHECK: under WSL2's WDDM memory manager, a server
# whose weights have been evicted to host RAM keeps answering /health with 200
# while decode throughput collapses by ~700x. "It loaded" proves nothing on this
# platform -- only a timed generation does. So we wait for /health, then actually
# generate and measure. A bad result is logged loudly but does NOT fail the unit:
# a restart loop at boot is worse than a slow server you can see in the journal.
set -uo pipefail

PORT="${PORT:-18020}"
URL="http://127.0.0.1:$PORT"
DEADLINE=$(( SECONDS + 840 ))
FLOOR="${READY_TPS_FLOOR:-15}"   # t/s below which we assume VRAM eviction

until curl -sf --max-time 5 "$URL/health" >/dev/null 2>&1; do
  if (( SECONDS > DEADLINE )); then
    echo "readycheck: /health never came up after ${SECONDS}s" >&2
    exit 0
  fi
  sleep 3
done
echo "readycheck: /health up after ${SECONDS}s; measuring real decode..."

REQ='{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"Count: 1 2 3"}],"max_tokens":64,"temperature":1.0,"top_p":0.95,"top_k":64,"stream":false}'
T0=$(date +%s.%N)
RESP=$(curl -sf --max-time 180 -H 'Content-Type: application/json' \
         --data-binary "$REQ" "$URL/v1/chat/completions" 2>/dev/null)
T1=$(date +%s.%N)

if [[ -z "$RESP" ]]; then
  echo "readycheck: WARNING -- server answers /health but generation FAILED." >&2
  echo "readycheck: treat this server as DOWN; check: journalctl -u muse-glimmer -n 50" >&2
  exit 0
fi

read -r TOK TPS < <(python3 -c '
import json,sys
r=json.loads(sys.argv[1]); dt=float(sys.argv[3])-float(sys.argv[2])
n=r.get("usage",{}).get("completion_tokens",0)
print(n, round(n/dt,1) if dt>0 else 0)' "$RESP" "$T0" "$T1" 2>/dev/null || echo "0 0")

if (( $(echo "$TPS < $FLOOR" | bc -l) )); then
  echo "readycheck: WARNING -- only ${TPS} t/s (${TOK} tokens). Expected ~140." >&2
  echo "readycheck: this is the WDDM eviction signature. VRAM is oversubscribed;" >&2
  echo "readycheck: check nvidia-smi and that nothing else holds GPU ${GPU:-0}." >&2
else
  echo "readycheck: OK -- ${TPS} t/s on ${TOK} tokens. Server is genuinely live."
fi
exit 0
