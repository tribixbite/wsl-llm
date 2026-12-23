# WSL-LLM

Local LLM inference on WSL2 + NVIDIA. Currently serves **Meta Muse Glimmer 1.5 30B
with 262k context, image and video input** on a single RTX 3090, via
[glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) (patched llama.cpp) with a
speculative drafter: **185 t/s** over a nine-prompt mix (126 for prose, 273 for code edits).

**Stack:** glimmer-turbo's llama-server (`muse-glimmer.service`) → llm-monitor proxy + dashboard
(`muse-monitor.service`, LAN :8090) → any OpenAI-compatible client.

See [docs/MUSE_GLIMMER_15.md](docs/MUSE_GLIMMER_15.md) for the full measured record.

---

## Where this actually lands vs. frontier models

Our aider score comes from the **official 225-exercise diff-format harness**
(**74.2% pass@2** at `medium` reasoning, **78.7%** at `xhigh`), so it can be compared with the published leaderboard. The earlier
83.1% covered only 71 python and javascript exercises.

### Artificial Analysis Intelligence Index v5.1 — the one apples-to-apples source

AA independently evaluates both our model and the closed frontier, so this is the only
defensible comparison here. Higher is better.

```
Claude Fable 5.2 (max)     ███████████████████████████████  61.6   closed
Claude Opus 5.5 (max)      ███████████████████████████      55.1   closed
Claude Opus 5.5 (xhigh)    ██████████████████████████       53.6   closed
Claude Sonnet 5.5 (max)    ██████████████████████████       52.0   closed
Claude Opus 5.5 (high)     ████████████████████████         47.6   closed
Claude Opus 5.5 (medium)   ███████████████████████          44.7   closed
Kimi K3.1 Pro              ██████████████████████           43.1   OPEN
DeepSeek V4.1 Flash (max)  ███████████████████              37.7   OPEN
Mistral 5 Flash (max)      ██████████████████               36.7   OPEN
Claude Haiku 5.5 (max)     █████████████████                34.1   closed
Claude Opus 5.5 (low)      ████████████████                 31.8   closed
Claude Haiku 5.5 (xhigh)   ████████████████                 31.2   closed
>> Muse Glimmer 1.5 (xhigh) ███████████████                 31.0   OPEN  <- us
Qwen4 35B A3B (xhigh)      ████████████                     23.9   OPEN
```

**So: our local model sits level with Claude Opus 5.5 at its _lowest_ effort setting
(31.0 vs 31.8), and just under Haiku 5.5 at xhigh.** Against Opus 5.5 at xhigh (53.6)
it is not close — roughly 58% of the index. That is the realistic framing for a 15 GB
file running on one consumer card.

Two corrections this surfaced, both worth stating plainly:

- **Meta published AA Index 34; AA's live board shows 31.0.** Part of that is a version
  change (Meta quoted v5.0.2, the board is now v5.1, and AA recalibrates between
  versions), so this is not necessarily an overclaim — but **31.0 on v5.1 is the number
  to compare against the Claude figures above**, since those are v5.1 too. Checking the
  rest of Meta's table against AA: MMMU-Pro (80 vs 80.3) and Briefcase Elo (1547 vs
  1545) reproduce almost exactly, while AutomationBench is well below the claim
  (65.0 vs **54.7**).
- **Muse Glimmer 1.5 is _not_ current open-weights SOTA.** It ranks **8th** of 184
  open-weight entries AA tracks. Kimi K3.1 Pro (43.1), DeepSeek V4.1 Flash (37.7) and
  Mistral 5 Flash (36.7) are all clearly ahead. They are also much larger models —
  **we have not verified which, if any, fit in 24 GB**, which is the open question
  worth answering next, not an assumption to rest on.

Where it *does* hold its own is vision: **MMMU-Pro 80.3** vs Opus 5.5 (max) 87.7 —
a far smaller gap than the general index, for a model you run locally for free.

### Our aider polyglot score

The **official** `aider/benchmark/benchmark.py` over all **225 exercises in diff format**
(aider `0.86.3.dev`, commit `5dc9490`, `--tries 2`, `reasoning_effort medium`):
**74.2% pass@2**, 23.6% pass@1, 99.6% well-formed, 64.3 s/case, 4.0 hours.
At `xhigh` on glimmer-turbo: **78.7% pass@2**, 30.2% pass@1, 107.3 s/case, 6.7 hours.

By language, at `medium`:

| language | n | pass@1 | pass@2 | s/case |
|---|---:|---:|---:|---:|
| python | 34 | 29.4% | **88.2%** | 43 |
| javascript | 49 | 16.3% | **85.7%** | 39 |
| go | 39 | 30.8% | **74.4%** | 44 |
| rust | 30 | 33.3% | **73.3%** | 49 |
| cpp | 26 | 11.5% | **65.4%** | 215 |
| java | 47 | 21.3% | **57.4%** | 49 |

The in-house whole-file harness scored 83.1% because it only covers python and
javascript, not because its format is easier: on the same 71 exercises whole-file solved
59 and diff solved 61. Use it for engine A/B tests only.

On the frozen leaderboard, both 74.2% and 78.7% would sit above `claude-opus-4 (32k thinking)` (72.0%)
and below `o3 (high)` (81.3%).

Another user on the aider Discord ran the same model at the same effort on the same
harness with NVFP4 and [Basalt](https://github.com/jesdga95/basalt) (a separate inference
engine) and got **73.3%** at 108.2 s/case. That is 165 solved against our 167, a tie. Their
hardware is not stated, so the difference in time says nothing about either engine.

### Does more reasoning help?

**Probably.** Over all 225 exercises, `xhigh` solved 177 against 167 for `medium`. The first-try
gain (68 against 53) is statistically significant; the two-try gain is not (p = 0.13). The
`xhigh` run also used the faster engine and Meta's INT4 files, so effort is the likely cause,
not a proven one. It used 4x the tokens and 1.7x the time per case.

An earlier test on 30 exercises (5 per language, fixed list), stock llama.cpp, diff format, two tries:

| `reasoning_effort` | solved | tokens/case | s/case |
|---|---:|---:|---:|
| `medium` (from the 225 run) | 24 / 30 | 3,975 | 72 |
| `medium` (repeat) | 22 / 30 | 4,086 | 67 |
| `high` | 19 / 30 | 15,074 | 233 |
| `xhigh` | 24 / 30 | 15,549 | 229 |

Thirty exercises can only show a large difference: no pair of rows is statistically
distinguishable. Use `xhigh` for hard coding work and `medium` when speed matters.

---

## Quick Start

```bash
git clone https://github.com/YOUR_USER/wsl-llm.git
cd wsl-llm
./install.sh                                  # base stack
sudo ./scripts/install-muse-service.sh        # Muse Glimmer as a boot service
```

### Options

```bash
./install.sh --admin-user myname --admin-password mypass     # Set admin credentials
./install.sh --domain llm.example.com                         # Enable Cloudflare tunnel
./install.sh --skip-build --skip-model                        # Config-only reinstall
./install.sh --yes                                            # Non-interactive
```

## Services

| Component | Port | Description |
|-----------|------|-------------|
| **`muse-glimmer`** ⭐ | 18020 | Muse Glimmer 1.5 on GPU 0 — glimmer-turbo (`ENGINE=turbo`), vision |
| **`muse-monitor`** ⭐ | 8090 | llm-monitor proxy + dashboard, LAN-facing, logs every request |
| LiteLLM | 4000 | OpenAI-compatible proxy with API key management |
| Open WebUI | 3000 | ChatGPT-like web interface |
| PostgreSQL | 5434 | LiteLLM database (Docker) |
| Cloudflare tunnel | — | Optional public access |
| ~~`llama-server`~~ | 8080 | Disabled — Qwen3.6 turboquant, kept as rollback |

Both Muse units are `enabled` and start on boot.

```bash
sudo systemctl restart muse-glimmer muse-monitor
journalctl -u muse-glimmer -f
systemctl status muse-glimmer
```

Tunables live in `~/muse-glimmer.conf` (template: `config/muse-glimmer.conf.template`).

> ⚠️ **Never `kill -9` the inference server.** SIGKILL leaks VRAM that WSL2 cannot
> reclaim without `wsl --shutdown`. The unit sets `SendSIGKILL=no` for this reason.

## Management

```bash
llm status              # All services + GPU state
llm health              # Health check endpoints
llm logs                # Tail server logs
llm bench quick         # Performance benchmark
llm model list          # Available models
llm key create USER     # Create API key for a user
llm info                # System info (GPU, PCIe, engines)
```

## Hardware Requirements

- **GPU:** 1 NVIDIA GPU with 24GB VRAM (tested: 2x RTX 3090; inference uses GPU 0)
- **CPU:** Any modern x86_64 (tested: Ryzen 9 5900X)
- **RAM:** 32GB+ recommended
- **OS:** Windows 11 + WSL2 Ubuntu 22.04+
- **CUDA:** Toolkit 12.x (driver provided by Windows)

## Performance

Nine prompts, three seeds each, 131k context with vision loaded, generated tokens over generation time
(`bench/muse-backend-speed.sh`, 2026-12-22):

| t/s | write code | edit code | math | json | prose | long context | **all** |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock llama.cpp 13562, `UD-Q4_K_XL` (production until 2026-12-22) | 77 | 122 | 129 | 103 | 54 | 149 | **87** |
| llama.cpp `a1798caa4` (36 commits newer) | 78 | 123 | 131 | 104 | 55 | 151 | **87** |
| **glimmer-turbo, Meta INT4 files (production)** | 163 | 273 | 287 | 231 | 126 | 256 | **185** |

Production moved to glimmer-turbo on 2026-12-22 (`ENGINE=turbo` in `~/muse-glimmer.conf`; set it
to `stock` and restart to go back). On the 30-exercise subset it solved 23 against 24 and 22 for
stock, at 41 s/case instead of about 70, and passed the same image, tool-call and 75k-token
recall checks. It must be built and its model files downloaded separately; see
[the doc](docs/MUSE_GLIMMER_15.md). The 225-exercise score above was measured on stock.

The older table below averages only three prompts, two of them easy to draft, so its 143.8
overstates everyday speed. It is still valid for comparing its own rows (stock llama.cpp,
`decode_TPS = completion_tokens / (wall − ttft)`, 800-token generations, 250 W cap, `--parallel 1`):

| Config | prose | code | json | **avg** |
|---|---:|---:|---:|---:|
| **Q4_K_XL + DFlash2(20) + vision, 131k** ⭐ | 68.9 | 175.0 | 187.7 | **143.8** |
| Q4_K_XL + DFlash2(3) — llama.cpp's default | 77.1 | 105.0 | 112.2 | 98.1 |
| Q4_K_XL + vision, no drafter | 39.1 | 39.0 | 38.8 | 39.0 |
| NVFP4 + DFlash2(3) + vision | 48.9 | 67.0 | 69.4 | 61.7 |

What mattered on stock llama.cpp:

- **The DFlash2 drafter is worth 2.5–3.7×.** Without it, 39 t/s.
- **`--spec-draft-n-max 20` is worth a further +54%** over llama.cpp's default of 3.
  Gains are uneven: code +76%, json +75%, prose roughly flat.
- **NVFP4 is the wrong quant for Ampere** — measured 35% *slower*, since sm_86 has no
  FP4 tensor cores and must dequantize in software. On stock llama.cpp use Unsloth `UD-Q4_K_XL`.

## Configuration

### Sampling — Muse Glimmer 1.5 (Meta official)

| Mode | temp | top_p | top_k | reasoning_effort |
|------|-----:|------:|------:|---|
| **All modes** | **1.0** | **0.95** | **64** | `xhigh` default |
| Coding / agents | 1.0 | 0.95 | 64 | `high` (Meta's advice; we bench at `medium`) |
| OCR / reading an image | **0.3** | 0.95 | 64 | `low` |

`top_k` is **64**, not Qwen's 20 — do not carry Qwen sampling over. The model always
emits reasoning in `reasoning_content`, so keep `max_tokens` ≥ 1000.

## API Usage

```bash
# Through the monitoring proxy (recommended — logs prompts, images and t/s)
curl http://192.168.1.32:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"Hello"}],"max_tokens":2000}'

# Ask the server to describe its own setup (model name, ctx, sampling, run command)
curl http://192.168.1.32:8090/api/connect
```

Multi-image input works with **no per-prompt limit** — verified 16/16 images read
correctly at ~90 tokens each. Image *output* is not supported: the model is
`image-text-to-text`.

## Windows Setup

```powershell
.\windows\setup-autostart.ps1    # Auto-start WSL + port forwarding on boot
```

### BIOS Recommendations (for stability)

- Disable ASPM (prevents GPU idle crash)
- Enable Above 4G Decoding + ReBAR
- Increase TDR timeout: see `windows/setup-windows.ps1`

> GPU power limits **cannot be set from WSL2** — `nvidia-smi -pl` returns
> `Insufficient Permissions` even as root, because GPU-PV puts the driver host-side.
> Run `windows/gpu-init.bat` as Administrator instead.

## Docs

- **[Muse Glimmer 1.5](docs/MUSE_GLIMMER_15.md)** ⭐ — current production: throughput,
  quality, draft-depth tuning, backend survey, vision/multi-image, systemd setup
- [Qwen3.8-27B spec](docs/QWEN38_PRODUCTION_SPEC.md) — superseded; rollback recipe
- [Qwen3.8-27B results](docs/QWEN38_RESULTS.md) — measured matrix and dead ends
- [Windows handoff](docs/WINDOWS_HANDOFF.md) — tasks that need native Windows
- [Qwen 3.6 35B-A3B](docs/QWEN36_BENCHMARKS.md) — TurboQuant fork comparison
- [Qwen 3.6 27B Dense](docs/QWEN36_27B_BENCHMARKS.md) — vLLM + MTP configs
- [Architecture](docs/architecture.md) · [Networking](docs/networking.md)

## Uninstall

```bash
./uninstall.sh
```

## License

Scripts and configuration: MIT. Models: see respective licenses
(Muse Glimmer: Apache 2.0; Qwen: Apache 2.0).
