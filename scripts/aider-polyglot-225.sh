#!/usr/bin/env bash
# Run the OFFICIAL aider polyglot benchmark: 225 exercises, diff format, 6 languages.
#
# This is the real `aider/benchmark/benchmark.py` (0.86.3.dev), NOT our in-house
# bench/aider_multi.py. Use this one when the number needs to be comparable to the
# published leaderboard or to runs shared by other people. Our harness sends WHOLE
# files and covers 2 languages, which is ~10 points easier -- its `--edit-format`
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
EFFORT="${2:-medium}"          # medium: xhigh costs ~4.5x for no measured gain
MODEL="${MODEL:-openai/muse-glimmer-1.5}"
PORT="${PORT:-8092}"           # GPU 1 bench lane; never production
CTX="${CTX:-65536}"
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

echo "== official aider polyglot: 225 exercises, diff format, effort=$EFFORT =="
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
    --read-model-settings /aider/.aider.model.settings.yml \
    --exercises-dir polyglot-benchmark \
    --new
