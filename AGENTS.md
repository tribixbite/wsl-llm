# WSL LLM project

Serves local LLMs on a desktop with two RTX 3090s. **Production: Muse Glimmer 1.5 30B on GPU 0**, engine
glimmer-turbo, OpenAI- and Anthropic-compatible API at `http://192.168.1.32:8090/v1`, model `muse-glimmer-1.5`.
Everything about it (settings, benchmarks, what was tried) is in `docs/MUSE_GLIMMER_15.md`.
`CLAUDE.md` only imports this file; edit this one.

## Which machine is this?

`nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader`

- `RTX 3090, 8.6` twice: the **desktop** (`nzxt`, user `matilda`, WSL2). The rest of this file is about it.
- `RTX 5080 Laptop, 12.0`: the **Legion laptop** (user `will`). Read `docs/QWEN38_27B_LEGION_BENCHMARKS.md`
  first; little below applies. Always `--parallel 1` and peak VRAM under 14.7 GiB. It crashes at random from
  a Windows kernel bug: checkpoint long runs, and do not revert the mitigations in `docs/HANDOFF-machine-and-autostart.md`.

## Rules that prevent damage

- **Never SIGKILL a GPU or inference process** (`kill -9`, `pkill -9`, `timeout -s KILL`): it leaks VRAM that
  only `wsl --shutdown` recovers. Use SIGTERM and wait.
- **Never install a Linux NVIDIA driver in WSL.** The driver comes from Windows (591.86); WSL gets only the CUDA toolkit.
- **CUDA builds use at most 6 jobs** (`-j6`); more has overheated the CPU and reset the machine.
- **Load one model at a time.** Two at once at full power has reset the machine.
- **Ask before changing or restarting production.** Experiments go on GPU 1, port 8091 or 8092.
- **Check a server by timing a real generation, not `/health`.** When VRAM overflows, Windows moves the model to
  system RAM without an error and it runs hundreds of times slower while `/health` still says ok.
- **Never commit secrets.** Templates use `{{PLACEHOLDERS}}`; real values are in `~/.config/wsl-llm/install.env`
  and `~/.config/api-keys.env` (never print or log either).
- Ask before `git push`. Commit messages carry no agent name.

## Hardware

2x RTX 3090 (24 GB, PCIe gen4 x8, no NVLink, 250 W each, set from Windows only), Ryzen 9 5900X, 64 GB DDR4,
Windows 11 + WSL2 Ubuntu 22.04. CUDA toolkits 12.6 (runtime for the services) and 12.9.

## Production services (systemd)

| Service | Port | What |
|---|---|---|
| `muse-glimmer` | 18020 | the model server: `scripts/serve-muse-glimmer.sh`, settings in `~/muse-glimmer.conf` |
| `muse-monitor` | 8090 | relay and dashboard: `scripts/llm-monitor.py`. Clients use this port, so requests are logged |
| `litellm` / `litellm-pg` | 4000 / 5434 | API gateway with keys, and its database |
| `open-webui`, `mcpo` (Docker) | 3000, 8000 | chat UI, and MCP tools for it |

Disabled on purpose, because they compete for the GPU: `llama-server`, `qwen38-vision`, `llama-server-watchdog`
(its `pkill -9` also hit the current server). `bin/llm` manages the old `llama-server`, not production.

```bash
sudo systemctl restart muse-glimmer      # about 40 s offline
journalctl -u muse-glimmer -f
ENGINE=turbo GPU=1 PORT=8091 ./scripts/serve-muse-glimmer.sh both    # a second copy for experiments
```

- Engine choice: `ENGINE=turbo` (185 t/s) or `ENGINE=stock` (87 t/s, the fallback) in `~/muse-glimmer.conf`.
- After any flag change check that `timings.draft_n` in a reply is above 0. llama-server adds up repeated
  `--spec-type` flags, rejects the mix and then serves without the drafter instead of stopping.
- `--parallel 1` stays: the fast path serves one request at a time.
- Since 2026-12-23: 262k context, images read on the GPU at up to 4,096 tokens, video input, engine build in `~/glimmer-turbo-next`.
  About 21.3 of 24.5 GB of VRAM is used, so nothing else fits on GPU 0. Rollback is noted in `~/muse-glimmer.conf`.
- After changing `CTX`, change `limit.context` in `config/opencode/opencode.jsonc` too and rerun `scripts/setup-opencode.sh`.

## Sampling for Muse Glimmer 1.5

temperature 1.0, top_p 0.95, top_k 64 for everything (0.3 for reading text from images). Never temperature 0.
Do not reuse Qwen's values. `reasoning_effort`: `xhigh` for hard coding (78.7 % on aider's 225 exercises), `medium` when
speed matters (74.2 %, a quarter of the tokens), `low` for extraction. The model always reasons first, in
`reasoning_content`; keep `max_tokens` at 1000 or more.

## Coding agents on the local model

`scripts/setup-opencode.sh` installs OpenCode and `config/opencode/opencode.jsonc`. Skills and global rules come from
`~/git/envyx`. Details: "Coding agents" in `docs/MUSE_GLIMMER_15.md`.

## Tests and benchmarks

```bash
python3 -m unittest discover -s tests        # the relay
./bench/muse-backend-speed.sh turbo-int4     # speed, on GPU 1
./scripts/aider-polyglot-225.sh              # aider's 225 exercises, 4 to 7 hours
```

- Results go in `bench/results/<model>/`. Compare aider runs on the same exercises: `benchmark.py` shuffles without a
  seed before `--num-tests`, so pin them with `--keywords`. Report pass@2.
- 30 exercises only show large differences. Two runs of the full 225 can differ by several exercises by chance.

## Repo map

`install.sh`, `bin/llm`, `config/*.template`, `services/*.template`: the installer for the older Qwen/LiteLLM/Open WebUI
stack; templates are filled in with `sed`. `scripts/`: servers, relay, setup. `bench/`: benchmarks and results.
`windows/`: Windows-side startup, power limit and firewall scripts. `skills/`: prompts for Open WebUI.

## Docs

- `docs/MUSE_GLIMMER_15.md`: current production, all measurements
- `docs/architecture.md`: system design and CUDA crash analysis; the retired Qwen stack is in its appendix
- `docs/networking.md`, `docs/CLIENT_SETUP.md`: LAN, firewall, tunnel, client settings
- `docs/WINDOWS_HANDOFF.md`, `docs/BIOS_AND_SYSTEM_OPTIMIZATION.md`: Windows and BIOS side
- `docs/QWEN38_RESULTS.md`, `docs/QWEN38_PRODUCTION_SPEC.md`: previous production model, with its rollback recipe
- `docs/QWEN36_BENCHMARKS.md`, `docs/QWEN36_27B_BENCHMARKS.md`, `docs/BENCHMARKS.md`, `docs/OPTIMIZATION_FINDINGS.md`: older models
