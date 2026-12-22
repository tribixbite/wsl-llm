#!/usr/bin/env bash
# Run the OFFICIAL aider polyglot benchmark: 225 exercises, diff format, 6 languages.
#
# This is the real `aider/benchmark/benchmark.py` (0.86.3.dev), NOT our in-house
# bench/aider_multi.py. Use this one when the number needs to be comparable to the
# published leaderboard or to runs shared by other people. Our harness sends WHOLE
# files and covers only python and javascript, so its score is higher -- its `--edit-format`
# flag is only a label in the YAML, it does not change what gets sent.
#
#   ./scripts/aider-polyglot-225.sh [RUN_NAME] [EFFORT]
#
# Runs inside the canonical Docker image, which matters twice over: it isolates
# unvetted model-generated code, and it pins all six toolchains (jest + exercism
# babel presets, openjdk-21, go1.21.5, rust, cmake+boost+tbb) so results are
# comparable and we cannot repeat the missing-pytest class of bug that silently
# scored every python exercise 0%.
set -euo pipefail

RUN_NAME="${1:-muse-glimmer-1.5-diff-225}"
EFFORT="${2:-medium}"          # xhigh scored 78.7% vs 74.2% for 4x the tokens; needs max_tokens 64000 (SETTINGS)
MODEL="${MODEL:-openai/muse-glimmer-1.5}"
PORT="${PORT:-8092}"           # GPU 1 bench lane; never production
CTX="${CTX:-65536}"
# Optional subset: comma-separated substrings of <lang>/exercises/practice/<name>.
# The harness shuffles unseeded, so --num-tests is NOT reproducible; use this for A/B runs.
KEYWORDS="${KEYWORDS:-}"
# CONT=1 resumes an interrupted run: finished exercises are kept, half-done ones start over.
# Pass the same RUN_NAME and KEYWORDS as the first time, or it goes on to all 225.
MODE_FLAG=--new; [[ "${CONT:-0}" == 1 ]] && MODE_FLAG=--cont
# Model settings path INSIDE the container (/benchmarks is ~/bench-run on the host).
SETTINGS="${SETTINGS:-/aider/.aider.model.settings.yml}"
REPO="$HOME/aider-bench"
BENCH="$HOME/bench-run"

[[ -d "$REPO" ]] || { echo "missing $REPO (git clone https://github.com/Aider-AI/aider.git)" >&2; exit 1; }
[[ -d "$HOME/polyglot-benchmark" ]] || { echo "missing $HOME/polyglot-benchmark" >&2; exit 1; }
mkdir -p "$BENCH"
docker image inspect aider-benchmark >/dev/null 2>&1 || {
  echo "building aider-benchmark image..." >&2
  docker build -f "$REPO/benchmark/Dockerfile" -t aider-benchmark "$REPO"; }

curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null || {
  echo "no server on $PORT -- start one:" >&2
  echo "  CTX=$CTX PORT=$PORT GPU=1 ./scripts/serve-muse-glimmer.sh both" >&2; exit 1; }

echo "== official aider polyglot: ${KEYWORDS:+SUBSET of }225 exercises, diff format, effort=$EFFORT =="
if [[ "$MODE_FLAG" == --cont ]]; then
  shopt -s nullglob; RUNS=("$BENCH"/*--"$RUN_NAME"); shopt -u nullglob
  (( ${#RUNS[@]} == 1 )) || { echo "CONT=1 needs exactly one run named $RUN_NAME, found ${#RUNS[@]}" >&2; exit 1; }
  RUN_DIR=${RUNS[0]}
  # The harness reuses an existing exercise folder as is, so drop any without a result.
  # Done in the container because it wrote those files as root.
  docker run --rm -v "$BENCH":/benchmarks aider-benchmark bash -c '
    shopt -s nullglob; rm -f /benchmarks/.restart
    for d in /benchmarks/*--"$1"/*/exercises/practice/*/; do
      if [ -f "$d/.aider.chat.history.md" ] && [ ! -f "$d/.aider.results.json" ]; then
        rel=${d#/benchmarks/*--"$1"/}; echo "restarting $rel"; rm -rf "$d"; echo "$rel" >> /benchmarks/.restart; fi
    done' _ "$RUN_NAME"
  if [[ -f "$BENCH/.restart" ]]; then
    while read -r rel; do
      docker run --rm -v "$BENCH":/benchmarks -v "$HOME/polyglot-benchmark":/src:ro aider-benchmark \
        cp -r "/src/$rel" "/benchmarks/$(basename "$RUN_DIR")/$(dirname "$rel")/"
    done < "$BENCH/.restart"
    docker run --rm -v "$BENCH":/benchmarks aider-benchmark rm /benchmarks/.restart
  fi
  RUN_NAME=$(basename "$RUN_DIR")
fi
exec docker run --rm \
  --memory=12g --memory-swap=12g \
  --add-host=host.docker.internal:host-gateway \
  -v "$REPO":/aider -v "$BENCH":/benchmarks \
  -v "$HOME/polyglot-benchmark":/benchmarks/polyglot-benchmark:ro \
  -e AIDER_DOCKER=1 -e AIDER_BENCHMARK_DIR=/benchmarks \
  -e OPENAI_API_BASE="http://host.docker.internal:$PORT/v1" \
  -e OPENAI_API_KEY=dummy \
  -e AIDER_MODEL_METADATA_FILE=/aider/.aider.model.metadata.json \
  aider-benchmark \
  python3 /aider/benchmark/benchmark.py "$RUN_NAME" \
    --model "$MODEL" \
    --edit-format diff \
    --tries 2 \
    --threads 1 \
    --num-ctx "$CTX" \
    --reasoning-effort "$EFFORT" \
    --read-model-settings "$SETTINGS" \
    --exercises-dir polyglot-benchmark \
    ${KEYWORDS:+--keywords "$KEYWORDS"} \
    "$MODE_FLAG"
