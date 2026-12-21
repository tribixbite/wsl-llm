# Muse Glimmer 1.5 30B — upgrade from Qwen3.8-27B (desktop `matilda`, 2× RTX 3090)

**Status:** evaluating on GPU 1. Qwen3.8-27B stays in production on GPU 0 until this
is measured and beats it.
**Date:** 2026-12-21. Model released 2026-12-18, so everything here is days old —
re-check upstream before trusting any "not supported yet" claim.

## What it is

Meta Superintelligence Labs' **Muse Glimmer 1.5**: a **29.6B dense vision-language
model** (incl. a ~1.8B ViT-G/14 perception encoder) built for local coding agents.

| | |
|---|---|
| Architecture | `muse-glimmer` — 52-layer decoder, gated attention, 32 Q / 2 KV heads |
| Attention | **13 of 52 layers** attend to the full context; the other 39 use a 2,048-token sliding window |
| Context | **1,048,576** tokens (8× the 131,072 of Glimmer 1.0) |
| Modalities | text + **images + video** (no audio) |
| Reasoning | `reasoning_effort` = `low` / `medium` / `high` / **`xhigh` (default)** |
| Speculative decoding | ships a **DFlash2 drafter** as a separate GGUF |
| License | Apache-2.0 |

The sliding-window majority is why 1M context is affordable: only the 13 full-attention
layers grow with context, at `13 × 2 KV heads × 128 × 2 (K+V) × 2 B` = **13 KiB/token**.
That is ~1.7 GiB at 131k and ~13 GiB at 1M — unusually cheap for a dense 30B.

## Why upgrade: it is a large jump over Qwen3.8-27B

Meta's published numbers (1.0 measured at `high`, the rest at `xhigh`; GGUF
quantization can move these):

| Benchmark | **Muse Glimmer 1.5** | Qwen3.8-27B (ours) | Qwen4-35B-A3B | Glimmer 1.0 |
|---|---:|---:|---:|---:|
| AA Intelligence Index v5.0.2 | **34** | 20 | 25 | 6 |
| AA-Briefcase v1.1 (Elo) | **1547** | 1391 | 1485 | 480 |
| AutomationBench | **65.0** | 48.2 | 57.9 | 6.8 |
| DeepSWE v1.1 | **74.1** | 49.1 | 63.0 | 4.4 |
| FrontierCode-AA 2.0 | **26.2** | 14.9 | 16.1 | 1.3 |
| Terminal-Bench 4.1 | **34.9** | 5.6 | 21.2 | 0.5 |
| OSWorld v2.1 | **32.1** | 22.4 | 17.2 | 1.9 |
| MMMU Pro | **80** | 76 | 76 | 74 |
| VideoMME v2 | **66.0** | 61.1 | 62.8 | 52.3 |
| ScreenSpot Pro | 72.6 | 60.2 | 70.0 | 60.4 |

It also emits **68% fewer output tokens per task** than Qwen4-35B-A3B (66.2K vs
205.1K), which matters more than raw t/s for agent work — fewer tokens to generate
beats a faster generator.

Unsloth calls it "the strongest model under 95B parameters". Treat vendor benchmarks
as directional; our own aider numbers are the ones that decide production.

## ⚠️ NVFP4 is the wrong variant for this machine

The upgrade was requested as "nvfp4 unsloth muse glimmer 30b". The model is right;
**NVFP4 is not**, on two independent grounds:

1. **Ampere has no FP4 tensor cores.** vLLM's own recipe lists NVFP4 as
   "NVIDIA Blackwell … or an RTX 4090 (weight-only)" — sm_86 is not on the list, and
   Unsloth's hardware table gives NVFP4's example hardware as **RTX 5090** only.
   On a 3090 the FP4 blocks must be dequantized in software, so it cannot beat a
   K-quant and has no speed upside.
2. **Unsloth's `UD-Q4_K_XL` is simply a better file.** It is converted directly from
   Meta's INT4 QAT checkpoint with **99.90% of weights matching the trained values**,
   versus **96.59%** for Meta's own GGUF — and it is **smaller** (15.69 vs 16.36 GB).

So the production pick is **`UD-Q4_K_XL`**. The NVFP4 GGUF was downloaded anyway and
measured head-to-head on GPU 1 so the comparison is evidence, not assertion — see
*Measured results* below.

Related upstream caution: llama.cpp issue **#27178** reports Muse Glimmer NVFP4
failing to load and then emitting one repeated token.

## Quant ladder (Unsloth, for a 24 GB card)

| Quant | Size | Fits 24 GB with vision + drafter? |
|---|---:|---|
| `UD-IQ2_XXS` | 10.74 GB | yes, lots of room |
| `UD-Q2_K_XL` | 12.44 GB | yes |
| `UD-Q3_K_XL` | 14.12 GB | yes |
| **`UD-Q4_K_XL`** ⭐ | **15.69 GB** | **yes — production pick** |
| `NVFP4` | 16.36 GB | loads, but see above |
| `UD-Q5_K_M` | 19.19 GB | tight; no room for both drafter and vision |
| `UD-Q5_K_XL` | 21.78 GB | no |
| `UD-Q6_K_XL` | 26.25 GB | no (exceeds VRAM alone) |
| `Q8_0` | 29.61 GB | no |
| `BF16` | 55.73 GB | no |

Companions: `dflash-…-Q4_K_M.gguf` **1.88 GB** (drafter),
`mmproj-…-Q8_0.gguf` **2.06 GB** / `-BF16.gguf` 3.85 GB (vision projector).

## Engine: llama.cpp, not vLLM

**vLLM cannot serve this model on a 3090.** Its only loadable 4-bit checkpoint is
NVFP4 (Blackwell / RTX 4090 weight-only); BF16 is 59.6 GB; and
`meta-models/Muse-Glimmer-1.5-30B-INT4` is explicitly **"not loadable"** by vLLM —
it stores Meta's packed INT4 scheme for engine authors. vLLM also wants **0.36.0+
nightly** (we run 0.28.0). TP=2 across our two cards is structurally impossible
under WSL2 GPU-PV anyway.

llama.cpp has first-class support: `src/models/muse-glimmer.cpp`,
`src/models/dflash2.cpp`, and a `conversion/muse_glimmer.py` converter.
**Glimmer 1.5 vision needs recent master** — it landed in #35153, with follow-ups
#35170 (video frame sampling) and #35195 (BF16 accumulation in the graph). Our build
was 2,903 commits behind and had 1.0 only; rebuilt for this.

### Use Unsloth's GGUF, not Meta's, for the drafter
llama.cpp issue **#26894** (Glimmer 1.0 era): binding the DFlash drafter
(`--spec-type draft-dflash`) crashed at load (`vector::_M_range_check`) when the
**target** was Meta's official GGUF, while the same drafter worked against Unsloth's.
The reporter attributed it to `attention.sliding_window_pattern` being encoded as an
array — but our downloaded Unsloth 1.5 file encodes it as a 52-element array too, so
that is not the whole story and the bug was likely fixed in the 2,903 commits since.
Treat it as a reason to prefer the Unsloth file, not as a current blocker.

### Verified GGUF metadata (as downloaded)
```
general.architecture              = muse-glimmer      block_count = 52
muse-glimmer.context_length       = 1048576
attention.head_count              = 32   head_count_kv = 2
attention.sliding_window          = 2048
attention.sliding_window_pattern  = [T,T,T,F, T,T,T,F, ...]  -> 13 full-attn layers
mmproj clip.vision.projector_type = muse-glimmer-1.5   (1.5-specific; needs new build)
dflash: arch=dflash block_count=5 block_size=16 selector_top_k=16
        target_layers = [2, 14, 26, 38, 50]
```
The 3-sliding / 1-full repeating pattern is what yields 13 full-attention layers.

## Sampling (Meta official — unchanged from Glimmer 1.0)

| Parameter | Value |
|---|---:|
| `temperature` | **1.0** |
| `top_p` | **0.95** |
| `top_k` | **64** |
| `reasoning_effort` | `xhigh` default; **`high`** for coding/agents, `low`/`medium` for quick extraction |

Note these differ from Qwen3.8 (which used top_k 20 and a 0.7/0.80 non-thinking
profile). Do not carry the Qwen sampling over.

⚠️ llama.cpp issue **#27975**: an external DFlash drafter changes outputs at
**temperature 0**, violating the spec-decode invariant. We serve at temp 1.0 so this
does not apply, but it rules out greedy A/B tests with the drafter attached — which
matches our earlier finding that DFlash only accelerates at temp 0 on other models.

## Run it

```bash
./scripts/serve-muse-glimmer.sh both      # vision + DFlash2 drafter (default)
./scripts/serve-muse-glimmer.sh fast      # drafter, no vision
./scripts/serve-muse-glimmer.sh vision    # vision, no drafter
./scripts/serve-muse-glimmer.sh text      # neither (A/B baseline)
```

Defaults to **GPU 1 / port 8091** so it never disturbs production on GPU 0:8090.
Override with `GPU=`, `PORT=`, `CTX=`.

`--no-mmproj-offload` keeps the vision projector in host RAM so **vision and the
drafter coexist** — the same trick that made vision and MTP fit together on the
Legion box.

`--parallel 1` is **mandatory**, as with every other model on this hardware: more
slots push VRAM to the edge and WSL2's WDDM silently evicts weights to host RAM,
collapsing decode by ~700× while `/health` still answers.
**Validate every config change with a timed generation, never `/health`.**

## Measured results

Measured on **GPU 1**, RTX 3090 @ 250 W, llama.cpp **build 13562** (`d0a75b311`),
ctx 32768, `--parallel 1`, Meta sampling (temp 1.0 / top_p 0.95 / top_k 64),
`reasoning_effort=low`, streaming, `decode_TPS = completion_tokens / (wall − ttft)`,
800-token generations. Harness: `bench/stream_bench.py --preset muse`.

### Throughput

| Config | prose | code | json | **avg** | VRAM |
|---|---:|---:|---:|---:|---:|
| Q4_K_XL + DFlash2, no vision | 75.4 | 107.3 | 109.7 | **97.5** | 18.6 GB |
| **Q4_K_XL + DFlash2 + vision** ⭐ | 74.3 | 104.9 | 104.4 | **94.6** | 18.6 GB |
| NVFP4 + DFlash2 + vision | 48.9 | 67.0 | 69.4 | 61.7 | 18.5 GB |
| Q4_K_XL + vision, no drafter | 39.1 | 39.0 | 38.8 | 39.0 | 18.5 GB |
| Q4_K_XL plain | 38.5 | 38.5 | 38.2 | 38.4 | 16.2 GB |
| NVFP4 plain | 38.2 | 37.9 | 37.8 | 38.0 | 16.2 GB |

Three things fall out of this:

1. **DFlash2 is the single biggest win on this model: 38.4 → 97.5 t/s = 2.54×.**
   Far better than MTP gave us on Qwen3.8. Always attach the drafter.
2. **Vision is nearly free: −3%** (97.5 → 94.6) with `--no-mmproj-offload` keeping the
   projector in host RAM. There is no reason to run without vision.
3. **NVFP4 is 35% slower than Q4_K_XL** (61.7 vs 94.6) — measured, on this hardware.

### Why NVFP4 loses, confirmed by measurement
Undrafted, the two quants are identical (38.0 vs 38.4 t/s) — plain decode is
memory-bandwidth-bound, so the format barely matters. The gap appears **only with the
drafter attached** (61.7 vs 94.6), i.e. in the compute-bound batched *verification*
step, where Ampere has to dequantize FP4 in software while K-quants hit hand-tuned
CUDA MMQ kernels. So NVFP4 on sm_86 costs ~35% exactly where speculative decoding is
supposed to pay off — on top of being a larger file (16.36 vs 15.69 GB) with lower
QAT fidelity (96.59% vs 99.90%). **Use `UD-Q4_K_XL`.**

### Vision
Verified end-to-end: read `GLIMMER-VISION-8823` from a generated PNG correctly in
**6.1 s** (97 completion tokens) at `temperature 0.3` (OCR-style tasks want low temp).
Note llama.cpp caps image tokens at 1024 by default though the model supports 4096 —
raise with `--image-max-tokens` if detailed/high-resolution images matter.

### Versus the Qwen3.8-27B server it would replace

| | Muse Glimmer 1.5 (GPU 1) | Qwen3.8-27B (GPU 0, production) |
|---|---:|---:|
| avg decode | 94.6 t/s | **107.4 t/s** |
| code decode | 104.9 t/s | **119.8 t/s** |
| Engine | llama.cpp 13562 | vLLM 0.28 W4A16+MTP |
| Context | **1,048,576** | 65,536 as configured |
| Vision | yes (−3%) | yes (−9%) |
| DeepSWE v1.1 | **74.1** | 49.1 |
| Terminal-Bench 4.1 | **34.9** | 5.6 |

Qwen3.8 is ~12% faster; Muse Glimmer 1.5 is far stronger per Meta's benchmarks and has
16× the context. For agentic/coding work the token-efficiency alone (68% fewer output
tokens per task than Qwen4-35B-A3B) should more than repay 12% decode speed.

### Quality (aider polyglot) — **83.1% pass@2**

python + javascript, n=71, `reasoning_effort=medium`, temp 1.0 / top_p 0.95 / top_k 64,
2 attempts, whole-file edit format — the same shape as the Qwen3.8 run that scored
77.0%, so the two are directly comparable.

| Language | n | pass@1 | pass@2 | avg s/ex |
|---|---:|---:|---:|---:|
| javascript | 37 | 62.2% | **94.6%** | 35.2 |
| python | 34 | 29.4% | **70.6%** | 45.4 |
| **TOTAL** | **71** | **46.5%** | **83.1%** | **41.2** |

| | Muse Glimmer 1.5 | Qwen3.8-27B |
|---|---:|---:|
| pass@2 | **83.1%** | 77.0% |
| cases well formed | **100.0%** | 92.4% |
| malformed responses | **0** | — |
| exhausted context windows | **0** | 21 |
| seconds per case | 41.2 | 58.1 |

So it is better on quality *and* finished each case faster, with no malformed replies
and no context exhaustion. The 10 python failures were dot-dsl, forth, go-counting,
grep, hangman, paasio, pov, rest-api, tree-building, wordy; javascript lost only
affine-cipher and palindrome-products.

For reference, the community run the user shared (NVFP4 on an RTX 5090, `xhigh`
effort, all 225 cases) scored **77.8% pass@2** at 237.7 s/case. Ours is a 71-case
subset at `medium`, so not a like-for-like comparison — but it is not worse.

> ⚠️ This run initially scored **0% on every python exercise**. The cause was the
> harness, not the model: `--py` defaulted to `/usr/bin/python3`, which has no
> pytest, so every test invocation failed with `No module named pytest`. Fixed in
> `05694cf`, which also preflights each language's test runner and aborts loudly
> rather than reporting a plausible-looking 0%. Same class of bug as the cpp/java
> temp-dir naming issue. **Never accept a 0% language without checking the runner.**

## ⭐ Production config (live since 2026-12-21)

Muse Glimmer 1.5 **replaced Qwen3.8-27B on GPU 0**. The LAN endpoint is unchanged —
same host, same port, same no-auth proxy — only the model name changed.

| | |
|---|---|
| OpenAI base URL | `http://192.168.1.32:8090/v1` |
| Model name | **`muse-glimmer-1.5`** |
| Context | **131072** |
| Recommended max_tokens | 4000 (min 1000) |
| API key | none (`not-needed`) |
| Backend | llama.cpp build 13562 |

```bash
CTX=131072 PORT=18020 GPU=0 ./scripts/serve-muse-glimmer.sh both
python3 scripts/llm-monitor.py --port 8090 --upstream http://127.0.0.1:18020
```

Measured **through the proxy** at 131k context on GPU 0:

| | prose | code | json | **avg** |
|---|---:|---:|---:|---:|
| production path | 77.1 | 105.0 | 112.2 | **98.1 t/s** |

VRAM 18.86 / 24.5 GB — 5.7 GB headroom. Note this is *faster* than the GPU 1
measurement (94.6) despite 4× the context, so the 131k context costs nothing
measurable; the GPU 1 figure was the slower of the two cards.

### Verified end-to-end
- timed text generation via proxy — 0.97 s
- LAN `192.168.1.32:8090` — reachable, correct reply
- **3-image prompt** — read `ALPHA-11, BETA-22, GAMMA-33` correctly in 13.9 s
- single image — read `GLIMMER-VISION-8823` in 6.1 s
- `/api/connect` — advertises model, 131072 ctx, and the **correct top_k 64**

### Operational notes
- **The model always emits reasoning**, even at `reasoning_effort=low` (~17 tokens
  for a trivial prompt). Keep `max_tokens` ≥ ~1000 for real work; very small caps can
  leave `content` empty while the budget goes to thinking.
- Reasoning arrives in **`reasoning_content`** (the proxy normalizes vLLM's newer
  `reasoning` to this name), with the answer in `content`.
- The first request after a cold start can return empty content; the server settles
  after one warm request. Benchmarks here include a warmup.
- `/api/connect` now reports **top_k 64** for Glimmer instead of Qwen's 20 — a client
  trusting the old value would have sampled the model wrong.
