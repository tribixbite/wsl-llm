#!/usr/bin/env bash
# Decode-speed A/B of llama.cpp builds for Muse Glimmer 1.5, on the GPU 1 bench lane.
# Every arm gets the same prompts, context, vision projector (on CPU) and sampling; each server
# is stopped with SIGTERM (SIGKILL leaks VRAM under WSL2). Results: bench/results/muse-glimmer-15/speed/
#   ./bench/muse-backend-speed.sh [arm ...]     default: all arms, current build first and last
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
PORT="${PORT:-8092}"; GPU="${GPU:-1}"; CTX="${CTX:-131072}"; SEEDS="${SEEDS:-3}"
TURBO="${TURBO:-$HOME/glimmer-turbo}"          # github.com/NevermindNilas/glimmer-turbo
UD="$HOME/models/muse-glimmer-15"; QAT="$HOME/models/muse-glimmer-15-int4"
OUT="bench/results/muse-glimmer-15/speed"; LOG="$HOME/bench-run/logs"; mkdir -p "$OUT" "$LOG"
UD_M="$UD/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"; UD_D="$UD/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
QAT_M="$QAT/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"; QAT_D="$QAT/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"

curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null && { echo "port $PORT is in use" >&2; exit 1; }

run_arm() { # <label> <llama-server> <model> <drafter> <stock|turbo>
  local label=$1 bin=$2 model=$3 draft=$4 kind=$5 pid
  local args=(-m "$model" -md "$draft" --mmproj "$UD/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf" --no-mmproj-offload
    -c "$CTX" -np 1 -ngl 99 -fa on --jinja --temp 1.0 --top-p 0.95 --top-k 64 --host 127.0.0.1 --port "$PORT")
  local env=(CUDA_VISIBLE_DEVICES="$GPU")
  if [[ $kind == turbo ]]; then   # the flags from glimmer-turbo's own run.sh
    env+=(SPEC_TREE_N=32 SPEC_TREE_GROW=0.01,0.5,0.8 LLAMA_ARG_BATCH=1536)
    args+=(-ngld 999 -ctk q8_0 -ctv q8_0 --spec-type draft-dflash --spec-draft-n-max 15)
  else                            # what production runs
    args+=(--spec-type draft-dflash2 --spec-draft-n-max 20)
  fi
  echo "=== $label"
  env "${env[@]}" "$bin" "${args[@]}" > "$LOG/speed-$label.log" 2>&1 & pid=$!
  for _ in $(seq 150); do curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null && break
    kill -0 $pid 2>/dev/null || { echo "server died:"; tail -15 "$LOG/speed-$label.log"; return 0; }; sleep 2; done
  rm -f "$TURBO/bench/results/$label.json"   # so a failed arm cannot leave old numbers behind
  python3 "$TURBO/bench/bench.py" "$label" --port "$PORT" --seeds "$SEEDS" || echo "bench failed for $label"
  echo "VRAM: $(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader)"
  cp "$TURBO/bench/results/$label.json" "$OUT/" 2>/dev/null || true
  kill -TERM $pid; wait $pid 2>/dev/null || true; sleep 5
}
ARMS=("$@"); [[ $# -gt 0 ]] || ARMS=(current latest latest-int4 turbo-int4 turbo-ud current-again)
for a in "${ARMS[@]}"; do case $a in
  current|current-again) run_arm "$a" "$HOME/llama.cpp/build/bin/llama-server" "$UD_M" "$UD_D" stock ;;
  latest)      run_arm "$a" "$HOME/llama.cpp-latest/build/bin/llama-server" "$UD_M" "$UD_D" stock ;;
  latest-int4) run_arm "$a" "$HOME/llama.cpp-latest/build/bin/llama-server" "$QAT_M" "$QAT_D" stock ;;
  turbo-int4)  run_arm "$a" "$TURBO/llama.cpp/build/bin/llama-server" "$QAT_M" "$QAT_D" turbo ;;
  turbo-ud)    run_arm "$a" "$TURBO/llama.cpp/build/bin/llama-server" "$UD_M" "$UD_D" turbo ;;
  *) echo "unknown arm $a" >&2; exit 1 ;; esac; done
python3 "$TURBO/bench/bench.py" --compare "${ARMS[@]}"
