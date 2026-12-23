#!/usr/bin/env bash
# Serve Meta Muse Glimmer 1.5 30B (dense VLM, 1M ctx) on one RTX 3090 via llama.cpp.
#
#   ./serve-muse-glimmer.sh [both|fast|vision|text]
#
# Modes:
#   both   (default) vision + DFlash2 drafter; projector on CPU unless MMPROJ_GPU=1
#   fast   DFlash2 drafter, no vision
#   vision vision only, no drafter
#   text   plain, no drafter, no vision  (baseline for A/B)
#
# NOTE ON QUANT: UD-Q4_K_XL, not NVFP4. NVFP4 needs Blackwell FP4 tensor cores
# (Ampere sm_86 has none), and Unsloth's Q4_K_XL is converted straight from Meta's
# INT4 QAT checkpoint with 99.90% of weights matching the trained values vs 96.59%
# for Meta's own GGUF -- better quality AND smaller (15.69 vs 16.36 GB).
set -euo pipefail

MODE="${1:-both}"
D="${MUSE_DIR:-$HOME/models/muse-glimmer-15}"
BIN="${LLAMA_BIN:-$HOME/llama.cpp/build/bin/llama-server}"
GPU="${GPU:-1}"                 # GPU 1 = experiment lane; GPU 0 runs production
PORT="${PORT:-8091}"
CTX="${CTX:-131072}"
NGL="${NGL:-99}"
# DFlash2 draft depth. llama.cpp defaults to 3, which leaves ~54% on the table.
# Measured sweep on one 3090 (avg of prose/code/json decode t/s):
#   3 -> 97.4 | 5 -> 117.6 | 8 -> 128.5 | 12 -> 131.6 | 16 -> 145.4
#   20 -> 150.2 (peak) | 24 -> 145.7 | 32 -> 142.2
# Deeper drafting helps structured output most (json 109 -> 206 t/s) and slightly
# HURTS prose (76 -> 68), which drafts poorly. llama.cpp clamps anything above 15 to 15 (the
# drafter's limit), so the 16-32 results above are one setting and their spread is noise.
DRAFT_N="${DRAFT_N:-20}"

QUANT="${QUANT:-UD-Q4_K_XL}"          # UD-Q4_K_XL (default) | NVFP4 | UD-Q3_K_XL ...
MODEL="$D/Muse-Glimmer-1.5-30B-$QUANT.gguf"
DRAFT="$D/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
MMPROJ="$D/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
SPEC_TYPE=draft-dflash2
EXTRA=()

# Vision, measured 2026-12-22 on glimmer-turbo (docs/MUSE_GLIMMER_15.md, "Vision settings"):
#   MMPROJ_GPU=1       read images on the GPU: 3 s instead of 37 s for a page, about 3 GB of VRAM
#   IMAGE_MAX_TOKENS=4096  the model's own limit; llama.cpp stops at 1024 and small text is lost
[[ "$MODE" != both || "${MMPROJ_GPU:-0}" == 1 ]] || EXTRA+=( --no-mmproj-offload )
[[ -z "${IMAGE_MAX_TOKENS:-}" ]] || EXTRA+=( --image-max-tokens "$IMAGE_MAX_TOKENS" )

# ENGINE=turbo: glimmer-turbo (github.com/NevermindNilas/glimmer-turbo), a llama.cpp patch with
# Ampere INT4 kernels and draft trees. 185 vs 87 t/s on bench/muse-backend-speed.sh, 2026-12-22.
# Its fast paths need Meta's INT4 files and a q8_0 cache; UD-Q4_K_XL only reaches 121 t/s.
# Set the values here, never by repeating flags: llama-server ADDS repeated --spec-type values,
# rejects the mix, and then serves with no drafter at all (54 t/s) instead of exiting.
[[ "${ENGINE:-stock}" == stock || "$ENGINE" == turbo ]] || { echo "unknown ENGINE: $ENGINE (stock or turbo)" >&2; exit 1; }
if [[ "${ENGINE:-stock}" == turbo ]]; then
  [[ "$MODE" == both || "$MODE" == fast ]] || { echo "ENGINE=turbo needs mode both or fast" >&2; exit 1; }
  T="${MUSE_INT4_DIR:-$HOME/models/muse-glimmer-15-int4}"
  BIN="${TURBO_BIN:-$HOME/glimmer-turbo/llama.cpp/build/bin/llama-server}"
  QUANT=INT4-Q4_K; DRAFT_N=15; SPEC_TYPE=draft-dflash
  MODEL="$T/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
  DRAFT="$T/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
  # builds from 37769c2 on take a 4th number: 0.01,0.5,0.8,0.1 (smaller trees at long contexts)
  export SPEC_TREE_N=32 SPEC_TREE_GROW="${SPEC_TREE_GROW:-0.01,0.5,0.8}" LLAMA_ARG_BATCH=1536
  EXTRA+=( -ngld 999 -ctk q8_0 -ctv q8_0 )
fi

[[ -f "$MODEL" ]] || { echo "missing $MODEL" >&2; exit 1; }

ARGS=(
  --model "$MODEL"
  --alias muse-glimmer-1.5
  --host 0.0.0.0 --port "$PORT"
  --ctx-size "$CTX"
  --n-gpu-layers "$NGL"
  --flash-attn on
  --parallel 1                 # MANDATORY: >1 pushes VRAM into WDDM eviction
  --jinja
  # Meta/Unsloth official sampling for Muse Glimmer 1.5 (same as 1.0)
  --temp 1.0 --top-p 0.95 --top-k 64
)

case "$MODE" in
  both)   ARGS+=( --mmproj "$MMPROJ"
                  -md "$DRAFT" --spec-type "$SPEC_TYPE" --spec-draft-n-max "$DRAFT_N" ) ;;
  fast)   ARGS+=( --no-mmproj -md "$DRAFT" --spec-type "$SPEC_TYPE" --spec-draft-n-max "$DRAFT_N" ) ;;
  vision) ARGS+=( --mmproj "$MMPROJ" ) ;;
  text)   ARGS+=( --no-mmproj ) ;;
  *) echo "unknown mode: $MODE" >&2; exit 1 ;;
esac
ARGS+=( ${EXTRA[@]+"${EXTRA[@]}"} )

echo "== Muse Glimmer 1.5 30B | quant=$QUANT mode=$MODE gpu=$GPU port=$PORT ctx=$CTX draft_n=$DRAFT_N =="
printf '%q ' "$BIN" "${ARGS[@]}"; echo
exec env CUDA_VISIBLE_DEVICES="$GPU" "$BIN" "${ARGS[@]}"
