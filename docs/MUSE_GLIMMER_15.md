# Muse Glimmer 1.5 30B — upgrade from Qwen3.8-27B (desktop `matilda`, 2× RTX 3090)

**Status:** in production on GPU 0 since 2026-12-21, replacing Qwen3.8-27B. Engine: glimmer-turbo since
2026-12-22; sections dated earlier describe stock llama.cpp.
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

### Checked against Artificial Analysis's live board (2026-12-21)

AA evaluates the model independently, so it is worth diffing the vendor table against
it. AA is now on Intelligence Index **v5.1** vs Meta's quoted v5.0.2, and AA
recalibrates between versions, so the index rows are not strictly comparable:

| | Meta claims | AA v5.1 measures |
|---|---:|---:|
| AA Intelligence Index | 34 (v5.0.2) | **31.0** |
| AA-Briefcase (Elo) | 1547 | 1545 ✓ |
| MMMU Pro | 80 | 80.3 ✓ |
| AutomationBench | 65.0 | **54.7** ✗ |

Briefcase and MMMU-Pro reproduce almost exactly; AutomationBench does not. **Use 31.0
when comparing against other models on AA's board**, since those are all v5.1.

### It is not open-weights SOTA

Unsloth calls it "the strongest model under 95B parameters", and the ~95B qualifier is
load-bearing. On AA's board it ranks **8th of 184 open-weight entries** — Kimi K3.1 Pro
(43.1), DeepSeek V4.1 Flash (37.7), Mistral 5 Flash (36.7), Amazon Ergo (34.8), Mistral
5 Nano (33.3) and Tencent Hy4 (32.2) are all ahead. Those are mostly much larger models
and **we have not verified which would fit in 24 GB** — that is the open question, not
a settled point. Within what actually fits on one 3090, this is still the best thing
we have measured.

Treat vendor benchmarks as directional; our own aider numbers are the ones that decide
production.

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

So the pick for stock llama.cpp is **`UD-Q4_K_XL`**. The NVFP4 GGUF was downloaded anyway and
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
| **`UD-Q4_K_XL`** ⭐ | **15.69 GB** | **yes — pick for stock llama.cpp** |
| `NVFP4` | 16.36 GB | loads, but see above |
| `UD-Q5_K_M` | 19.19 GB | tight; no room for both drafter and vision |
| `UD-Q5_K_XL` | 21.78 GB | no |
| `UD-Q6_K_XL` | 26.25 GB | no (exceeds VRAM alone) |
| `Q8_0` | 29.61 GB | no |
| `BF16` | 55.73 GB | no |

Companions: `dflash-…-Q4_K_M.gguf` **1.88 GB** (drafter),
`mmproj-…-Q8_0.gguf` **2.06 GB** / `-BF16.gguf` 3.85 GB (vision projector).

## Persistence: systemd (survives reboot)

```bash
sudo ./scripts/install-muse-service.sh      # one-time; the only step needing root
sudo systemctl restart muse-glimmer muse-monitor
systemctl status muse-glimmer
journalctl -u muse-glimmer -f
```

Two units, both `enabled`:

| unit | what | port |
|---|---|---|
| `muse-glimmer.service` | glimmer-turbo server (`ENGINE=turbo`), GPU 0, vision | 18020 |
| `muse-monitor.service` | `llm-monitor.py` proxy + dashboard, LAN-facing | 8090 |

Tunables live in **`~/muse-glimmer.conf`** (template:
`config/muse-glimmer.conf.template`), read by both units as an `EnvironmentFile`.
It is plain `KEY=VALUE` — no shell quoting, no spaces around `=`.

### Three things this setup deliberately guards against

**1. `SendSIGKILL=no`.** SIGKILL on this process leaks VRAM that WSL2 cannot reclaim
without `wsl --shutdown` — it cost us 21 GB once. The unit sends only SIGTERM and
waits up to 180 s. A hung stop is strictly better than a leak. Verified: a full
`systemctl stop` returns GPU 0 to **19 MiB**.

**2. Three enabled units used to race us for the GPUs on boot.** The box had been up
154 days, so this was latent and had never actually fired. All are now **disabled**,
not deleted — they remain the documented rollback path:

| disabled unit | what it would have done |
|---|---|
| `llama-server.service` | started Qwen3.6 turboquant on **GPU 0 :8080** |
| `qwen38-vision.service` | started Qwen3.8 vision on GPU 1 |
| `llama-server-watchdog.timer` | `pkill -9 -x llama-server` — see below |

Roll back with `sudo systemctl enable --now <unit>`
(stop `muse-glimmer` first; the unit declares `Conflicts=` for both servers, so
neither can co-run with us even if started by hand).

`systemctl mask` is *not* usable on these three: their real unit files live at
`/etc/systemd/system/<unit>`, the exact path a mask symlink would occupy, so mask
fails with `File ... already exists`. `disable` is what actually stops the boot race.

**3. The watchdog matched our process by name.** It ran
`pkill -9 -x llama-server` — and the Muse server binary *is* `llama-server`. Its
health probe is hardcoded to port 8080, so against our server on 18020 it would have
failed every probe and SIGKILLed us every 30 s, leaking VRAM each time. It now
restarts via `systemctl` (cgroup-scoped, honours `KillSignal=SIGTERM`) and counts
processes within the unit's own cgroup rather than machine-wide.

### Readiness is a real generation, not `/health`

`ExecStartPost=scripts/muse-readycheck.sh` waits for `/health`, then **generates 64
tokens and measures throughput**, because on WSL2 a server whose weights have been
evicted to host RAM keeps answering `/health` with 200 while decode collapses ~700×.
Below 15 t/s it logs the eviction signature loudly. It never fails the unit — a
restart loop at boot is worse than a slow server you can see in the journal.

Note the readycheck reports ~75 t/s (~40-50 on stock), *not* the 185 t/s headline: it is a
64-token prose-ish generation where load-in and prefill dominate, and prose is
exactly the case DFlash2 drafts worst. It is a liveness probe, not a benchmark.

## ⭐ glimmer-turbo — production engine since 2026-12-22, 2.1x faster than stock

[glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) patches llama.cpp with INT4
kernels written for Ampere, tree drafting and fused q8_0 attention. Measured on GPU 1 at
250 W, 131k context, vision projector on CPU, nine prompts x three seeds, generated tokens
over generation time (`bench/muse-backend-speed.sh`, raw data in `bench/results/muse-glimmer-15/speed/`):

| t/s | stock 13562 | latest | latest, INT4 | **turbo, INT4** | turbo, UD-Q4_K_XL | stock again |
|---|---:|---:|---:|---:|---:|---:|
| write code | 77 | 78 | 78 | **163** | 110 | 78 |
| edit code | 122 | 123 | 98 | **273** | 164 | 123 |
| math | 129 | 131 | 129 | **287** | 181 | 130 |
| json | 103 | 104 | 110 | **231** | 136 | 104 |
| prose | 54 | 55 | 55 | **126** | 78 | 55 |
| long context | 149 | 151 | 130 | **256** | 202 | 150 |
| **all** | **87** | **87** | **84** | **185** | **121** | **88** |
| tokens per step | 3.36 | 3.32 | 3.21 | 4.41 | 4.39 | 3.36 |
| ms per step | 38.6 | 38.1 | 38.2 | 23.8 | 36.2 | 38.2 |
| long-prompt read, t/s | 1201 | 1210 | 1173 | 1567 | 1224 | 1210 |
| VRAM, MiB | 19,865 | 19,853 | 19,853 | 17,757 | 18,955 | 19,865 |

- It needs **Meta's own INT4 files** and a q8_0 cache. With `UD-Q4_K_XL` it reaches 121.
- **Updating llama.cpp gains nothing**: `a1798caa4` is 36 commits newer and measures the same.
- **Build** (commit `b8068df` on llama.cpp `e922afc`): `git clone` the repo to `~/glimmer-turbo` and
  run its `install.sh` with at most 6 build jobs (more has overheated this CPU). Ours was built with
  CUDA 12.9 for arch 86, and runs on the 12.6 runtime the service uses. The two model files go in
  `~/models/muse-glimmer-15-int4`; the vision projector still comes from `~/models/muse-glimmer-15`.
- **Switch:** set `ENGINE=turbo` or `ENGINE=stock` in `~/muse-glimmer.conf`, then
  `sudo systemctl restart muse-glimmer` (about 40 s offline).

**Quality and features, same tests on both engines** (30-exercise subset, `medium`):

| | stock llama.cpp | glimmer-turbo |
|---|---:|---:|
| aider, solved of 30 | 24 and 22 (two runs) | **23** |
| aider, s/case | 72 and 67 | **41** |
| 6 numbers in 6 images | 6/6 in 65.8 s | 6/6 in 63.8 s |
| tool calls | 5/5 | 5/5 |
| recall, 27,660-token log | 5/5, 136 t/s | 5/5, 249 t/s |
| recall, 75,018-token log | 5/5, 172 t/s | 5/5, 265 t/s |

- No quality difference was visible, but n=30 would only show a large one. No malformed
  replies, server errors or runaway generations in that run.
- Not tested: prompts over 75k tokens, days of uptime, or two clients at once (its author
  says only one request at a time gets full speed).
- **`--spec-type` accumulates.** Our first coding run passed it twice; llama-server rejected the
  mix, logged one error and served with no drafter at 54 t/s. That run (21/30, 100 s/case) is
  discarded. After any flag change, check that `timings.draft_n` in a reply is above 0.

### Vision settings, context size and the 2026-12-22 engine update (measured on GPU 1)

| | projector on CPU, 1,024 tokens | GPU, 1,024 | **GPU, 4,096** |
|---|---:|---:|---:|
| 6 small images | 22.4 s | 1.5 s | **1.3 s** |
| page 1240x1754, 22 px text | 36.6 s, 39/40 rows | 2.9 s, 40/40 | **7.1 s, 40/40** |
| screenshot 1920x1080, 14 px text | 39.0 s, 25/40 | 4.7 s, 26/40 | **7.8 s, 38/40** |
| 4K screenshot, 20 px text | 38.7 s, 4/40 | 4.5 s, 6/40 | **12.4 s, 38/40** |
| VRAM of the whole card, MiB | 17,672 (131k context) | 20,960 (262k) | 22,252 (262k) |

One run each, random six-character ids, `reasoning_effort` low, temperature 0.3. About 950 MiB of the VRAM was in use before.

- **`MMPROJ_GPU=1` and `IMAGE_MAX_TOKENS=4096`** turn this on. 4,096 is also what Meta's own server example uses.
- **262,144 tokens of context fit with it.** At 233,105 prompt tokens it found 10 of 10 planted numbers and read an
  image after them. Reading took 233 s (1,009 t/s), the next turn read 141 tokens and wrote at 88 t/s. VRAM stayed at 22.3 GB.
- **Engine commit `37769c2`** against `b8068df`, both built with CUDA 12.9, four answers per length:

| context | read, old / new | write, old / new |
|---|---:|---:|
| 8,000 | 1591 / 1575 t/s | 212 / 216 t/s |
| 60,000 | 1410 / 1421 | 194 / 185 |
| 110,000 | 1098 / 1140 | 165 / 169 |

  Reading gains 4 % at 110k. The writing differences are within run-to-run noise. It needs
  `SPEC_TREE_GROW=0.01,0.5,0.8,0.1`; the test build is in `~/glimmer-turbo-next`.
- **In production since 2026-12-23**, all of the above. Repeated there through the relay: page 40/40 in 6.8 s, 1080p 38/40 in
  6.3 s, 4K 39/40 in 11.6 s, 21.3 GB of VRAM on the card after the tests.
- **Video input works** (`{"type": "input_video", "input_video": {"data": "<base64>"}}`): a 9 s 640x360 clip took 2.7 s and 833
  prompt tokens, a 60 s 1080p clip 61.5 s and 15,767 tokens; all on-screen texts were read in order. One synthetic clip each.
  - Ubuntu 22.04's ffmpeg 4.4.2 is too old: its `ffprobe` rejects `stream_side_data`, and the server only reports "Failed to load
    image or audio file". Production uses the static 9.1 build from github.com/BtbN/FFmpeg-Builds in `~/.local/opt/ffmpeg/bin`,
    set with `LLAMA_ARG_VIDEO_FFMPEG_DIR` in `~/muse-glimmer.conf`.

## Coding agents

`scripts/setup-opencode.sh` installs OpenCode 2 with `config/opencode/opencode.jsonc`. It loads the envyx skills from
`~/.claude/skills` and `~/.agents/skills`, global rules from `~/.config/opencode/AGENTS.md`, project `AGENTS.md` files, plugins, and
MCP servers (Context7 and DeepWiki are set up). `opencode` starts it; `--model glimmer/muse-glimmer-1.5#xhigh` picks the effort.

- **Only the local model is allowed** (`provider.use` policy). Without it OpenCode also lists its hosted free models and
  every Bedrock model that `~/.aws` credentials can reach.
- `git push`, `git reset`, `sudo`, `gh` and `rm -rf` ask first; SIGKILL commands are blocked. `opencode run --auto` approves
  the ones that ask, but not the blocked ones. This is a guard against mistakes, not a sandbox.

Four agents, three runs each, same task: repair a small TypeScript library with failing tests, add a missing function, commit.
Scored with eight hidden tests, `medium` effort (Claude Code's own effort setting was left alone):

| agent | solved | seconds | first prompt, tokens | rules and skills |
|---|---:|---|---:|---|
| **OpenCode 2.6.7** | 3/3 | 53, 47, 56 | 16,114 | all, plus permissions, plugins and MCP |
| Pi 1.11.0 | 3/3 | 38, 39, 43 | 6,239 | `~/.agents/skills`; smallest prompt |
| Codex 0.153.2 | 3/3 | 46, 51, 48 | 10,770 | `~/.agents/skills` |
| Claude Code 2.1.354 | 3/3 | 83, 83, 69 | 14,882 | all, but Anthropic does not support other models |

One small task does not rank them; it shows all four can drive this model. Later turns reuse the prompt cache and read only what is new.

The relay passes the server's own error codes on (it used to answer 502 to everything), so an agent sees a full context and can
compact, and it records tool calls for the chat, Anthropic and Responses APIs. That needs a `muse-monitor` restart to go live.

## Faster-backend survey (2026-12-21) — superseded at the top by glimmer-turbo

The 143.8 below averages three prompts; stock does 87 on the nine-prompt mix above. The
ExLlamaV3 figures came from someone else's prompts, so ratios between the two are rough.

Checked every alternative runtime. **The biggest win was inside llama.cpp itself**
(draft depth, +54%). This survey predates our glimmer-turbo test.

| Backend | Muse Glimmer 1.5 support | Usable on a 3090? | Measured / reported |
|---|---|---|---|
| **llama.cpp + DFlash2(20)** ⭐ | full: text, vision, video, drafter | **yes** | **143.8 t/s prod / 150.2 peak** (ours) |
| ExLlamaV3 1.7.4 | full: `muse_glimmer.py`, vision, `muse_glimmer_assistant.py` DFlash2 | yes | **52.8 t/s** (3090 field report) |
| vLLM 0.36+ | yes, but NVFP4 or BF16 only | **no** | — |
| SGLang | yes upstream | **no** (same quant problem) | — |
| Transformers | day-0, incl. drafter | yes, but slow | not competitive |

### ExLlamaV3 — faster undrafted, but it loses on drafting
ExLlamaV3 genuinely supports this model (`architecture/muse_glimmer.py`, a quantized
vision tower, and `muse_glimmer_assistant.py` implementing Meta's "assistant" as a
DFlash2 drafter). EXL3 quants exist at 2.5–6.0 bpw plus EXL3 drafters. There is even
an **RTX 3090 field report** (exllamav3 #805, 2026-12-19) confirming it loads with
vision + drafter in 20.40 GiB at 262k ctx. Its numbers, 500-token completions, warm:

| config | decode t/s | acceptance |
|---|---:|---:|
| no drafter | 48.6 | — |
| default (15 + dynamic gate) | **52.8** | 39% |
| `num_draft_tokens=3` | 55.6 | 48% |
| best-case prompt (count 1→100) | 139.9 | 52% |

Read against ours on the same GPU:

- **Undrafted, ExLlamaV3 is ~27% faster than llama.cpp** (48.6 vs our 38.4) — EXL3's
  kernels really are better at plain decode.
- **Drafted, llama.cpp is ~2.7× faster** (143.8 vs 52.8). Their DFlash2 adds only
  **+8.6%** (48.6 → 52.8) where ours adds **+291%** (38.4 → 150.2).

Their DFlash2 integration is simply immature: acceptance 39%, and it was still being
fixed — PR **#803** ("bypass target lm_head pre_scale/softcap", +28–63% on Muse
Glimmer 1.5, verified lossless on HumanEval/GSM8K) landed only after that report.
Even granting the full +63%, EXL3 would reach ~86 t/s, still far behind 143.8; and its
*best-case cherry-picked* prompt (139.9) is merely our average. **Not worth migrating.**
Revisit only if DFlash2 breaks in llama.cpp, since EXL3 is the faster undrafted engine.

### vLLM and SGLang remain blocked
Both support the architecture upstream, but neither can load a 4-bit checkpoint on
Ampere: NVFP4 needs Blackwell, BF16 is 59.6 GB, Meta's packed INT4 has no loader, and
**no AWQ/GPTQ quant of 1.5 exists** (only a W4A16 of the older 1.0). SGLang's generic
~7% edge over llama.cpp is irrelevant without the 2.5× drafter.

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

### Is there an Unsloth INT4?

Yes: `UD-Q4_K_XL` **is** it. [Unsloth's guide](https://unsloth.ai/docs/models/muse-glimmer#int4-qat-analysis)
says it is converted from Meta's INT4 checkpoint and matches 99.90% of the trained weights, against
96.59% for Meta's own GGUF, which glimmer-turbo needs. They measure the two as equally far from
the full-precision model (mean KLD 0.0668 each). `UD-IQ4_XS` is closer (0.0311) at the same size,
and `UD-Q5_K_XL` (0.0105, 21.8 GB) and up closer still, but whether that raises coding scores is
untested, and Q5 leaves too little room on one 24 GB card for our context and drafter.

### On stock llama.cpp, use Unsloth's GGUF for the drafter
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

### ⭐ Draft depth is worth +54% — `--spec-draft-n-max 20`

> llama.cpp clamps this to **15**, the drafter's limit (`exceeds the trained block size 16`), so
> the 16, 20, 24 and 32 rows ran the same setting and their spread is noise. The gain over the
> default of 3 is real.

llama.cpp defaults DFlash2 to **n_max=3** while the drafter's own `block_size` is 16.
Raising it is the single largest free win found on this model. Full sweep, GPU 1,
same config otherwise:

| `--spec-draft-n-max` | prose | code | json | **avg** |
|---:|---:|---:|---:|---:|
| 3 *(llama.cpp default)* | 76.4 | 106.3 | 109.5 | 97.4 |
| 5 | 76.4 | 145.3 | 131.2 | 117.6 |
| 8 | 73.6 | 138.4 | 173.4 | 128.5 |
| 12 | 69.4 | 162.0 | 163.4 | 131.6 |
| 16 | 67.5 | 162.7 | 206.0 | 145.4 |
| **20** ⭐ | 72.3 | 186.8 | 191.5 | **150.2** |
| 24 | 71.9 | 160.5 | 204.6 | 145.7 |
| 32 | 76.2 | 160.2 | 190.2 | 142.2 |

**20 is the optimum (+54% over the default)**, and it degrades past that as wasted
draft work outweighs the acceptance gain. The benefit is very uneven by workload:
**code +76% and json +75%, while prose barely moves** — predictable, structured output
drafts well; prose does not. Since this box is used for coding, that is the right
trade. `DRAFT_N` in `scripts/serve-muse-glimmer.sh` defaults to 20.

**Quality is unaffected.** Re-running the full aider benchmark at n_max=20 gave
**81.7% pass@2 vs 83.1%** at n_max=3 — identical pass@1 (46.5% both), a
one-exercise difference at n=71, which is ~0.3 SE at temp 1.0 and therefore noise,
with 100% well-formed and 0 malformed in both runs. Seconds per case fell 41.2 → 35.6.
Treat the two as tied, not as a proven regression *or* a proven identity.

### Throughput

| Config | prose | code | json | **avg** | VRAM |
|---|---:|---:|---:|---:|---:|
| **Q4_K_XL + DFlash2(20) + vision, 131k** ⭐ | 68.9 | 175.0 | 187.7 | **143.8** | 18.9 GB |
| Q4_K_XL + DFlash2(3), no vision | 75.4 | 107.3 | 109.7 | 97.5 | 18.6 GB |
| Q4_K_XL + DFlash2(3) + vision | 74.3 | 104.9 | 104.4 | 94.6 | 18.6 GB |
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
QAT fidelity (96.59% vs 99.90%). **On stock llama.cpp use `UD-Q4_K_XL`.**

### Vision and multi-image

Verified end-to-end: read `GLIMMER-VISION-8823` from a generated PNG correctly in
**6.1 s** (97 completion tokens) at `temperature 0.3` (OCR-style tasks want low temp).

**Multi-image input: yes, and with no engine-imposed cap.** Unlike vLLM — where
`--limit-mm-per-prompt` defaulted to `{"image":{"count":1}}` and silently rejected any
2-image prompt until we raised it — **llama.cpp has no per-prompt image-count limit
at all**. The only ceiling is context. Measured through the production proxy:

| images | result | time | prompt tokens | ~tokens/image |
|---:|---|---:|---:|---:|
| 1 | correct | 6.1 s | 294 | — |
| 3 | 3/3 correct | 13.9 s | 460 | ~98 |
| 4 | 4/4 correct | 16.5 s | 566 | ~98 |
| 8 | 8/8 correct | 32.0 s | 958 | ~98 |
| 16 | **16/16 correct** | 50.6 s | 1406 | ~87 |

At ~90 tokens/image against a 131,072 context, well over a thousand images fit in
principle; 16 were read without a single mistake. Per-image cost scales linearly and
accuracy did not degrade with count.

(These times are with the projector on the CPU; see "Vision settings" for the GPU.)

Relevant knobs: llama.cpp caps image tokens at **1024 by default though the model
supports 4096** — raise with `--image-max-tokens` for detailed or high-resolution
images (costs VRAM and prefill). `--image-min-tokens` and `--mtmd-batch-max-tokens`
tune the floor and the encode batch.

**Image output: not supported, and cannot be.** Muse Glimmer 1.5 is
`image-text-to-text` — images and video in, text only out. There is no image
generation path, in this model or in llama.cpp. For "out" in the plumbing sense, the
monitor proxy does capture and persist every inbound image: verified 300 images on
disk under `~/.local/share/llm-monitor/images`, 9,560 of 10,091 logged requests
carrying images, and the 16-image request stored all 16.

### Versus the Qwen3.8-27B server it replaced

| | Muse Glimmer 1.5 (GPU 1) | Qwen3.8-27B (GPU 0, production) |
|---|---:|---:|
| avg decode | **143.8 t/s** | 107.4 t/s |
| code decode | **175.0 t/s** | 119.8 t/s |
| Engine | llama.cpp 13562 | vLLM 0.28 W4A16+MTP |
| Context | **1,048,576** | 65,536 as configured |
| Vision | yes (−3%) | yes (−9%) |
| DeepSWE v1.1 | **74.1** | 49.1 |
| Terminal-Bench 4.1 | **34.9** | 5.6 |

With draft depth tuned, Muse Glimmer 1.5 is now **faster as well as stronger** — it
beats the Qwen3.8 stack by 34% on average and 46% on code, with 16× the context. The
earlier "~12% slower" trade no longer applies; that was at llama.cpp's default draft
depth of 3.

### Quality, house harness (aider polyglot, whole-file) — **83.1% pass@2**

> **For external comparison use the official 225/diff runs below: 74.2% at `medium`, 78.7% at `xhigh`.**
> This is the *house* harness: 71 python and javascript exercises, whole-file editing, for
> A/B testing engines. Its score is higher because of the languages, not the edit format.

python + javascript, n=71, `reasoning_effort=medium`, temp 1.0 / top_p 0.95 / top_k 64,
2 attempts, whole-file edit format — the same shape as the Qwen3.8 run that scored
77.0%, so those two are directly comparable to each other.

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

The 77.8% pass@2 / 237.7 s/case RTX 5090 `xhigh` run shared from the aider Discord is
**Qwen3.8-27B**, not Muse Glimmer, so it says nothing about effort on this model.

> ⚠️ This run initially scored **0% on every python exercise**. The cause was the
> harness, not the model: `--py` defaulted to `/usr/bin/python3`, which has no
> pytest, so every test invocation failed with `No module named pytest`. Fixed in
> `05694cf`, which also preflights each language's test runner and aborts loudly
> rather than reporting a plausible-looking 0%. Same class of bug as the cpp/java
> temp-dir naming issue. **Never accept a 0% language without checking the runner.**

### Official 225-exercise diff run — **74.2% pass@2** (the comparable number)

Run 2026-12-21 on the **real** `aider/benchmark/benchmark.py`, all 225 exercises, diff
format, 6 languages, `--tries 2`, `--threads 1`, `reasoning_effort medium`, aider
`0.86.3.dev` @ commit `5dc9490` — the same harness *and the same aider commit* as the
Discord user's Basalt run below.

```yaml
- dirname: 2026-12-21-12-38-59--muse-glimmer-1.5-q4kxl-dflash2-diff-225
  test_cases: 225
  model: openai/muse-glimmer-1.5
  edit_format: diff
  commit_hash: 5dc9490
  reasoning_effort: medium
  pass_rate_1: 23.6
  pass_rate_2: 74.2
  pass_num_1: 53
  pass_num_2: 167
  percent_cases_well_formed: 99.6
  error_outputs: 2
  num_malformed_responses: 1
  num_with_malformed_responses: 1
  user_asks: 158
  lazy_comments: 1
  syntax_errors: 0
  indentation_errors: 0
  exhausted_context_windows: 0
  prompt_tokens: 2992846
  completion_tokens: 837553
  test_timeouts: 0
  total_tests: 225
  command: aider --model openai/muse-glimmer-1.5
  date: 2026-12-21
  versions: 0.86.3.dev
  seconds_per_case: 64.3
  total_cost: 0.0000
```

Total wall time **4.02 h** (251 min) on one RTX 3090 at 250 W, $0.00.

| language | n | pass@1 | pass@2 | s/case | tokens/case |
|---|---:|---:|---:|---:|---:|
| cpp | 26 | 11.5% | 65.4% | 215 | 10,655 |
| go | 39 | 30.8% | 74.4% | 44 | 2,879 |
| java | 47 | 21.3% | 57.4% | 49 | 3,121 |
| javascript | 49 | 16.3% | 85.7% | 39 | 2,452 |
| python | 34 | 29.4% | 88.2% | 43 | 2,426 |
| rust | 30 | 33.3% | 73.3% | 49 | 3,299 |

**Why this is lower than 83.1%: the other four languages.** On the same 71 exercises
whole-file solved 59 and diff solved 61, a tie. cpp, go, java and rust together solved 95 of
142 (67%). An earlier version of this doc blamed the diff format for an "8.9-point
inflation"; that was wrong. Pass@1 on those 71 was lower here (14 against 33), and we have
not established why.

**`user_asks: 158` counts prompts, not exercises.** 153 of them are "Attempt to fix lint
errors?" on the 26 cpp exercises, because aider parses `.h` files as C and reports valid C++
headers as broken. cpp alone took about 39% of the total time.

### Full 225 at `xhigh`: **78.7% pass@2** (2026-12-22)

Same harness and aider commit as the `medium` run, but on glimmer-turbo with Meta's INT4 files,
`max_tokens` 64,000 and a 3,600 s timeout. Results:
`bench/results/muse-glimmer-15/aider-polyglot-225-xhigh-2026-12-22.yml`.

| | `medium` (stock llama.cpp) | `xhigh` (glimmer-turbo) |
|---|---:|---:|
| pass@1 | 53 (23.6%) | **68 (30.2%)** |
| pass@2 | 167 (74.2%) | **177 (78.7%)** |
| completion tokens/case, mean / median | 3,722 / 2,655 | 15,002 / 8,466 |
| s/case, mean / median | 64.3 / 42.9 | 107.3 / 61.9 |
| total time | 4.0 h | 6.7 h |

| language | n | `medium` pass@2 | `xhigh` pass@1 | `xhigh` pass@2 | s/case | tokens/case |
|---|---:|---:|---:|---:|---:|---:|
| cpp | 26 | 65.4% | 11.5% | **76.9%** | 395 | 50,826 |
| go | 39 | 74.4% | 43.6% | **76.9%** | 63 | 9,501 |
| java | 47 | 57.4% | 29.8% | **70.2%** | 72 | 10,714 |
| javascript | 49 | 85.7% | 26.5% | **81.6%** | 73 | 10,620 |
| python | 34 | 88.2% | 29.4% | **88.2%** | 62 | 8,631 |
| rust | 30 | 73.3% | 36.7% | **80.0%** | 78 | 12,200 |

- **pass@1 improved significantly** (25 exercises gained, 10 lost, exact McNemar p = 0.017).
  **pass@2 is 10 higher but could still be chance** (23 gained, 13 lost, p = 0.13).
- The engine and model file changed along with the effort, so effort is the likely cause of the
  gain, not a proven one. On the 30-exercise subset glimmer-turbo and stock tied at `medium`.
- `xhigh` used 4.0x the tokens. The faster engine kept that to 1.7x the time per case.
- Java and C++ gained most. JavaScript went from 42 to 40.
- Two test timeouts and two exhausted-context reports counted as they fell; nothing was rerun.
- 35 exercises failed in both runs, 190 passed in at least one.

### The earlier 30-exercise effort test (2026-12-22)

> Too small to show the gain that the full `xhigh` run above found on pass@1.

30 exercises, 5 per language, fixed list in `bench/results/muse-glimmer-15/effort-subset-30.txt`.
The three 2026-12-22 runs shared one stock server and a 64,000 `max_tokens` cap. The first row
is taken from the 225 run (32,000 cap, never reached on these exercises):

| effort | pass@1 | pass@2 | tokens/case | s/case | median s |
|---|---:|---:|---:|---:|---:|
| `medium`, from the 225 run | 7 | **24 / 30** | 3,975 | 72 | 43 |
| `medium`, repeat | 9 | **22 / 30** | 4,086 | 67 | 42 |
| `high` | 10 | **19 / 30** | 15,074 | 233 | 114 |
| `xhigh` | 8 | **24 / 30** | 15,549 | 229 | 134 |

- Paired by exercise, no two rows differ significantly. The largest gaps are `high` against
  `xhigh` and against the first `medium` run (0 to 5 each, exact McNemar p = 0.06). Do not
  read this as "`high` is worse"; with n=30 only a large effect would show.
- Extra thinking did not rescue the hard ones: `cpp/meetup`, `cpp/parallel-letter-frequency`,
  `java/go-counting`, `python/dot-dsl` and `python/go-counting` failed in all four runs.
- **Long thinking can loop.** One `high` and one `xhigh` generation repeated itself until the
  64,000-token cap (~3 minutes each). Always set `max_tokens` when raising effort.
- The `high` run was interrupted after 18 exercises and resumed; the half-finished exercise
  was rebuilt from source first.

**Use `xhigh` for hard coding work and for a best score; `medium` when speed matters.**

### Other people's runs, from the aider Discord

None of these are ours.

| | Muse Glimmer 1.5, `medium` | Qwen3.8-27B, `xhigh` | "llama.cpp xhigh" |
|---|---:|---:|---:|
| stack | NVFP4 with Basalt | NVFP4, RTX 5090 | llama.cpp |
| cases / format | 225 / diff | 225 / diff | not stated |
| pass@1 / pass@2 | 25.8 / **73.3** | 32.9 / **77.8** | not stated |
| completion tokens/case | 3,845 | 30,878 | not stated |
| prompt tokens/case | 16,419 | 12,546 | not stated |
| s/case | 108.2 | 237.7 | 503.4 (~175 t/s) |

- [Basalt](https://github.com/jesdga95/basalt) is an inference **engine**, not a drafter. The
  official version is Blackwell-only; Ampere forks exist and are untested here.
- The first column is the same model, harness, aider commit and effort as our run: 165
  solved against our 167, **a tie**. Its hardware is not stated, so the difference in time
  (108.2 against 64.3 s/case) cannot be credited to the engine or the quant.
- The 503.4 s/case report gives no model settings or harness beyond that line. Our own `xhigh`
  subset took 229 s/case, 3.3x our `medium`, with 3.9x the tokens.

### Higher scores other people report (checked 2026-12-22)

| who | score | setup | sample |
|---|---|---|---|
| [u/createthiscom](https://www.reddit.com/r/LocalLLaMA/comments/1yq7px1/i_like_to_try_new_models_muse_glimmer_15_anyone/) | "79 - 80%" | `UD-Q4_K_XL` and NVFP4, llama.cpp; effort not stated | not stated |
| [u/timelordmm](https://www.reddit.com/r/LocalLLM/comments/1yp8i9y/glimmer_15_is_3x_slower_than_qwen_4_35b_in/) | 34 of 34 | Meta INT4, llama.cpp, one RTX 3090 | python only (ours: 30 of 34) |
| [mariolukas.de](https://www.mariolukas.de/lokale-llm-coding-benchmark-aider-rx-7600-xt/) | 73% | `UD-Q4_K_XL`, llama.cpp, `medium`, diff | 33 exercises |

The first uses the same model file and engine type we did, so neither explains the gap to our
74.2% at `medium`. At `xhigh` we score 78.7%, about the same as that report. An 81.4% report could
not be found; it would be 183 solved against our 177, within run-to-run variation.

### Exact aider command (both runs)

```bash
cd ~/git/wsl-llm/bench
python3 aider_multi.py \
  --url http://127.0.0.1:8092 --model muse-glimmer-1.5 \
  --langs python,javascript --n 37 \
  --temp 1.0 --top-p 0.95 --top-k 64 \
  --effort medium --effort-style top_level \
  --tries 2 --jobs 1 \
  --tag "3090-muse-glimmer-1.5-q4kxl-dflash2-draft20" \
  --out results/muse-glimmer/aider_draft20.json
```

`--n 37` is **per language**, and it is a cap, not a count: python has only 34
exercises available and javascript 37, so n = **71**, not 74. The `draft_n=3` run is
byte-identical except `--tag ...-medium` and `--out ...aider_py_js.json`.

Flags that matter:
- `--effort-style top_level` — Muse Glimmer takes `reasoning_effort` as a **top-level**
  OpenAI field; the default `kwargs` style (`chat_template_kwargs`) is the Qwen path.
- `--top-k 64` — the harness default is 20 (Qwen). Passing it is **not optional**.
- `--tries 2` — pass@2 is the aider leaderboard metric and is worth ~2x pass@1.
- Both runs targeted **port 8092 on GPU 1**, never production, so benching could not
  disturb the LAN endpoint.
- The runner preflight must print `runner preflight OK for: python,javascript`. If it
  aborts, fix it — a missing `pytest` silently scores every python exercise 0%.

## ⭐ Production config (live since 2026-12-21)

Muse Glimmer 1.5 **replaced Qwen3.8-27B on GPU 0**. The LAN endpoint is unchanged —
same host, same port, same no-auth proxy — only the model name changed.

| | |
|---|---|
| OpenAI base URL | `http://192.168.1.32:8090/v1` |
| Model name | **`muse-glimmer-1.5`** |
| Context | **262144** (131072 until 2026-12-23) |
| Recommended max_tokens | 4000 (min 1000) |
| Draft depth | 15 with draft trees (stock: 20 requested, clamped to 15) |
| API key | none (`not-needed`) |
| Backend | glimmer-turbo, `ENGINE=turbo` in `~/muse-glimmer.conf` (stock: llama.cpp 13562) |

```bash
MMPROJ_GPU=1 IMAGE_MAX_TOKENS=4096 SPEC_TREE_GROW=0.01,0.5,0.8,0.1 \
TURBO_BIN=~/glimmer-turbo-next/llama.cpp/build/bin/llama-server \
LLAMA_ARG_VIDEO_FFMPEG_DIR=~/.local/opt/ffmpeg/bin \
ENGINE=turbo CTX=262144 PORT=18020 GPU=0 ./scripts/serve-muse-glimmer.sh both
python3 scripts/llm-monitor.py --port 8090 --upstream http://127.0.0.1:18020
```

Stock llama.cpp, measured **through the proxy** at 131k context on GPU 0 (three prompts):

| | prose | code | json | **avg** |
|---|---:|---:|---:|---:|
| stock, draft depth **20** | 68.9 | 175.0 | 187.7 | **143.8 t/s** |
| stock, draft depth 3 (before tuning) | 77.1 | 105.0 | 112.2 | 98.1 t/s |

VRAM (stock) 18.91 / 24.5 GB — 5.7 GB headroom. The 131k context costs nothing measurable:
this beats the 32k GPU 1 figure, since only 13 of 52 layers hold a growing KV cache.

### Verified end-to-end (stock, 2026-12-21)
- timed text generation via proxy — 0.97 s
- LAN `192.168.1.32:8090` — reachable, correct reply
- **3-image prompt** — read `ALPHA-11, BETA-22, GAMMA-33` correctly in 13.9 s
- single image — read `GLIMMER-VISION-8823` in 6.1 s
- `/api/connect` — advertises model, 131072 ctx, and the **correct top_k 64**

### Operational notes

- **It is a service now.** `sudo systemctl restart muse-glimmer muse-monitor`,
  `journalctl -u muse-glimmer -f`. Config in `~/muse-glimmer.conf`.
- **Never `kill -9` the server** — SIGKILL leaks VRAM WSL2 cannot reclaim without
  `wsl --shutdown`. The unit sets `SendSIGKILL=no` for exactly this reason.
- **The model always emits reasoning**, even at `reasoning_effort=low` (~17 tokens
  for a trivial prompt). Keep `max_tokens` ≥ ~1000 for real work; very small caps can
  leave `content` empty while the budget goes to thinking.
- Reasoning arrives in **`reasoning_content`** (the proxy normalizes vLLM's newer
  `reasoning` to this name), with the answer in `content`.
- The first request after a cold start can return empty content; the server settles
  after one warm request. Benchmarks here include a warmup.
- `/api/connect` now reports **top_k 64** for Glimmer instead of Qwen's 20 — a client
  trusting the old value would have sampled the model wrong.
