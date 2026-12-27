# Qwen4-35B-A3B on llama.cpp — setup & teardown

Local Qwen4-35B-A3B inference server (llama.cpp, Docker) with vision and MTP draft-model speculative decoding. Running here on the **omen** machine since 2026-12-17.

**In a nutshell:** a 35B-parameter model on a 12 GB RTX 3060 works because of **MoE expert offloading with GPU expert caching** — see [How it fits on a 12 GB GPU](#how-it-fits-on-a-12-gb-gpu).

**Full handoff plan:** [`qwen4-35b-llamacpp-setup-plan.md`](qwen4-35b-llamacpp-setup-plan.md) — every step, the exact commands, and the fallback settings that were ultimately not needed. This README is the distilled, current-state version.

## Current default engine: Strata 0.2.42 (adopted 2026-12-24)

[Strata](https://github.com/Niko1221/Strata) (MIT, MoE engine) in Docker, serving the **same GSQ-RCO IQ3_XXS files** (mounted read-only) at the same `-c 163840`, q4_0 KV. Same `bench.py` prompts, 3 runs each, both servers measured the same day:

| Prompt | qwen4 (llama.cpp) read / write | Strata read / write |
|---|---|---|
| 59 tok | 101 / 56.4 tok/s | 201 / 140.7 tok/s |
| 4,060 tok | 1,059 / 59.4 tok/s | 1,834 / 128.4 tok/s |
| 32,060 tok | 1,082 / 56.7 tok/s | 1,808 / 123.2 tok/s |

- Long prompts (Strata only, different text from the 2026-12-18 llama.cpp test): 140,057 tok read 1,616 / write 116.7; 162,057 tok read 1,566 / write 121.6. A fact planted at the top was recalled both times.
- Spot checks passed: vision (two shapes, reader on CPU), one tool call via the Anthropic `/v1/messages` API.
- VRAM ~11.4 GB. System RAM in use ~21-23 GB of 31 while loaded.
- **204,800 context (the running setting)**, same day: 59 / 4,061 / 32,060 tok read 203 / 1,826 / 1,797 and wrote 131.1 / 123.5 / 115.8 tok/s; a 203,858 tok prompt read 1,524 and wrote 105.9, with the planted fact recalled. VRAM ~11.4 GB, no allocation failures. Vision and tool call passed.
- A short real Claude Code session through `qwen-claude` (run a failing test, fix, re-run) succeeded.
- Not tested: long multi-turn sessions, output quality beyond the checks above, sampler defaults (not matched to the llama.cpp `compose.yaml`).
- **`PARALLEL: "2"` (running since 2026-12-25):** one connection wrote 137.1 / 127.8 / 115.3 tok/s at 59 / 4k / 32k; 2 requests together wrote 56 and 64 tok/s each. A 203,858 tok prompt recalled the planted fact (1 of 1); vision and tool call passed. RAM in use ~24 GB of 31 (~6 GB available). Results: `bench-results-strata-parallel2.txt`.
- **`PARALLEL: "4"` (tried 2026-12-24, not kept):** one connection wrote 136.7 / 122.8 / 115.6 tok/s at 59 / 4k / 32k, the same as with 1 slot. 4k-token prompts sent together: 2 requests wrote 64 and 56 tok/s each; 4 wrote 36-47 each; total throughput including reading 95 (1) / 99 (2) / 131 (4) tok/s. System RAM in use rose from ~22 to ~26 GB of 31 (~4 GB available). The 203,858 tok single request recalled the planted fact on 1 of 2 runs (the failed run's answer was not captured). Several long contexts at once: not tested. Results: `bench-results-strata-parallel4*.txt`.
- Setup: `~/models/strata/` (`compose.yaml`, key in `.env`, same key as llama.cpp; `bench-strata.py`, `check.py`); Docker volume `strata-data` is 19.3 GB. Port 8090, LAN-reachable and key-protected. Model ID `qwen4-35b-a3b-gsq-rco-iq3_xxs`. `FAMILY` must be `qwen4-35b-a3b` (`qwen` means Flash-Next). `restart: "no"`.
- Start: `cd ~/models/strata && docker compose up -d`. Stop: `docker compose stop`.
- Fall back to llama.cpp: `cd ~/models/strata && docker compose stop && docker start qwen4` (`qwen-claude` detects which is running).
- Results: `~/models/qwen4/bench-results-strata.txt`, `bench-results-strata-checks.txt`, `bench-results-strata-200k.txt`, `bench-results-qwen4-2026-12-24.txt`.

**The sections below describe the llama.cpp setup, now the fallback**, unless they say otherwise.

## What's where

| Path | What it is |
|---|---|
| `~/models/qwen4/` | The model files (55 GB total), `compose.yaml`, `bench.py`, `SHA256SUMS`, `before.txt` (container-state snapshot taken at setup) |
| `127.0.0.1:8090` | The OpenAI-compatible API (mapped to the container's 8080) |
| `~/qwen-setup/` | This README + the handoff plan |

Model: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` build `IQ3_XXS` (main 15 GB) + ngram BF16 draft shard (39 GB, passed as an extra `--ple` shard) + mmproj vision encoder (861 MB). All SHA-256 verified at download.

## Daily use

```bash
# start
cd ~/models/qwen4 && docker compose up -d

# stop (frees ~11 GB of VRAM)
cd ~/models/qwen4 && docker compose down

# health
curl -s http://127.0.0.1:8090/health   # {"status":"ok"} — health needs no key
```

The API access is **key-protected** (added 2026-12-17 when it was opened to the LAN): every `/v1/*` request needs `Authorization: Bearer <key>`. The key is in `compose.yaml` (`--api-key`) — generate a new one with `openssl rand -hex 16` and run `docker compose up -d` after changing it.

### Using local models with Claude Code

The server natively speaks the Anthropic Messages API (`/v1/messages`), so Claude Code can use it directly — no proxy. `qwen-claude` (lives in this repo, symlinked in `~/models/qwen4` and `~/.local/bin`) derives the API key, context size (`-c` / `-np`), and server address **live from `compose.yaml`** — locally on the Omen, or over SSH from any other machine with key access (its first job on a foreign host is `ssh omen.local`). `--show` prints what it resolved; other flags: `--compact-window N` (sets `CLAUDE_CODE_AUTO_COMPACT_WINDOW`, e.g. `62000`), `--compact-on-error` (sets `CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT=1` — only compact once the API rejects an oversized request). Everything else passes through to `claude`. Under the hood it is just environment variables:

```bash
ANTHROPIC_BASE_URL=http://omen.local:8090 \
ANTHROPIC_AUTH_TOKEN=<key from compose.yaml> \
ANTHROPIC_MODEL=qwen4 \
CLAUDE_CODE_MAX_CONTEXT_TOKENS=163840 \
API_TIMEOUT_MS=600000 \
claude
```

Notes (from Claude Code's model-config docs, verified 2026-12-17):
- `CLAUDE_CODE_MAX_CONTEXT_TOKENS=163840` matches this server's `-c`. For unrecognized model IDs like `qwen4` it applies on its own; without it Claude Code assumes 1M tokens (the "isn't recognized" warning) and will build prompts larger than the server can hold. **Bump it if you change `-c` in compose.yaml** (`qwen-claude` does this automatically).
- Keep the model name `qwen4` (truthful) rather than a `claude-*` alias: with a recognized alias this variable is *ignored* unless compaction is also disabled, and the alias would claim a context the server doesn't have.
- All model slots can be pinned to the same server (`ANTHROPIC_DEFAULT_SONNET_MODEL=qwen4`, `ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4`, …) so background and flash-tier calls land here too; `ANTHROPIC_SMALL_FAST_MODEL` is the deprecated name.
- On unrecognized IDs Claude Code gates capability features by name-matching; `ANTHROPIC_DEFAULT_OPUS_MODEL_SUPPORTED_CAPABILITIES` (values like `thinking,effort`) can re-enable them, but only set what the model actually supports.
- If compaction feels too eager, `CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT=1` makes Claude Code compact only after the API actually rejects a too-long request (then you see a hard API error instead of graceful compaction).
- `API_TIMEOUT_MS=600000` matters: a fresh 30k-token prompt takes ~30 s of context processing before the first token.

**Access from any device on the home network** — `http://192.168.1.118:8090` (the WebUI lives at `/`; it asks for the API key on first use). From outside the network, use the SSH tunnel to localhost instead:

```bash
ssh -N -L 8090:127.0.0.1:8090 omen.local
# then open http://127.0.0.1:8090
```

> **If you want it loopback-only again** (e.g. no longer trust the network): in `compose.yaml`, change the port mapping back to `"127.0.0.1:8090:8080"`, drop the `--api-key` line, and `docker compose up -d`.

**After a reboot it does NOT come back on its own** (`restart: "no"` — a deliberate choice so the GPU isn't grabbed at boot; run `up -d` manually).

### Quick API examples

```bash
# chat (reasoning arrives in message.reasoning_content, answer in message.content)
curl -s http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":200}'

# vision: send an image as {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,<b64>"}}
```

## How it fits on a 12 GB GPU

**In a nutshell: MoE expert offloading with GPU expert caching.** The model file is 15 GB and the card has 12 GB, yet it runs at 45–66 tok/s with a 163,840-token context. The pieces, each tied to a flag in `compose.yaml`:

1. **The model is sparse.** Qwen4-35B-A3B is a Mixture-of-Experts model: 35B parameters in total, but each token routes through only 8 of 256 experts (~3B parameters). Most of the file is expert weights that sit idle for any given token, so the GPU doesn't need all of it.
2. **Experts live in system RAM; hot ones are cached on the GPU.** `-ngl all -ncmoe 30` puts every layer on the GPU except the expert tensors of 30 layers, which stay in RAM (`--n-cpu-moe`). `--moe-cache-mib 1024` reserves a small GPU-side cache for frequently used experts, so most tokens avoid a trip to RAM. `-lm mmap` loads lazily; `--moe-cache-cpu-share 0` leaves the cache entirely on the GPU.
3. **The big embedding table stays off the GPU.** `-ot per_layer_token_embd=CPU` (tensor override) keeps the large per-layer token embedding table in RAM. It is only a lookup, so it costs no speed. The 39 GB ngram `--ple` file is the same idea and never touches VRAM.
4. **Speculative decoding hides the RAM latency.** `--spec-type draft-mtp --spec-draft-n-max 2` drafts a few tokens ahead and verifies them in one pass, so several tokens share one trip through the slow expert path. Acceptance is ~60–76%, which keeps generation from collapsing.
5. **The hybrid architecture keeps the KV cache tiny.** Only ~10 of 41 blocks use full attention, each with 2 KV heads. With `-ctk q4_0 -ctv q4_0` that is ~5.6 KB per token, so 163,840 tokens cost ~0.9 GB. This is what made the long-context tune possible (a denser model like Bonsai 2.5 27B has a much heavier KV cache; see below).

**Limits:** VRAM sits at ~11.5–11.7 of 12 GB, so context, KV precision and `--moe-cache-mib` trade against each other (see the context ladder). Generation speed is bounded by system RAM bandwidth (DDR4, running at 3467 MT/s, see the RAM note below) and the 3060's own bandwidth, not compute.

**Names to search for:** "MoE expert offloading" (llama.cpp: `--cpu-moe` / `--n-cpu-moe`), "expert caching/prefetching" (e.g. the Mixtral offloading paper, MoE-Infinity, Fiddler), "CPU-GPU hybrid inference" (e.g. ktransformers), and "tensor override" (`-ot`).

### Which models this works for

The trick works when most of a model's weights sit idle on any given token and the rest are small enough to live in VRAM.

**Must have**
1. **A sparse MoE architecture.** The share of weights used per token must be small (here 8 of 256 experts, ~3B of 35B active). A dense model reads every weight on every token, so offloading any of it just makes every token wait on RAM.
2. **Experts that dominate the file.** The always-on parts (attention, shared layers, norms) plus KV cache and compute buffers must fit in VRAM with room to spare.
3. **Per-tensor placement in the runtime.** llama.cpp provides `--n-cpu-moe` and `-ot`; this build also has `--moe-cache-mib` (the GPU expert cache). Without a cache it still works, but slower.
4. **Enough system RAM for the offloaded experts**, plus OS overhead.

**Strongly helps**
5. **Skewed expert usage**, so a small GPU cache gets a high hit rate. Near-uniform routing makes the cache much less useful.
6. **Few active experts per token**, which keeps the per-token transfer from RAM small. RAM-to-GPU bandwidth sets your speed.
7. **A small KV cache:** hybrid or linear-attention layers, few KV heads, KV quantization. This is what allowed 163,840 tokens here.
8. **A draft or MTP head** for speculative decoding, which hides the RAM latency.
9. **A tolerable quantization** (~3 bits per weight here).

**Poor fits:** dense models (Bonsai 2.5 27B had no sparsity to exploit and a heavier KV cache); MoEs with a large active-parameter count (little saving over dense); MoEs with many full-attention layers or many KV heads (KV eats the VRAM).

**Rule of thumb:** active parameters ≲ 10% of total, and non-expert weights + KV + buffers must fit in VRAM. Speed is then roughly bounded by RAM-to-GPU bandwidth times the expert-cache miss rate.

## Rebuilding from scratch (if the model files or container are gone)

1. Check preconditions: ≥100 GB free on `/`, `127.0.0.1:8090` unbound, GPU idle, and the pinned image supported (`docker compose run --rm qwen4 --help | grep -E -- '--ple|--moe-cache-mib|draft-mtp'`).
2. Recreate `~/models/qwen4/SHA256SUMS` and `download.sh` from the handoff plan (steps 2–3); download in `tmux new -s qwen4` so a drop doesn't kill it — `curl -C -` resumes, and an HTTP 416 on rerun just means the file is complete.
3. Recreate `compose.yaml` and `bench.py` exactly as in the handoff plan (steps 4 and 7 — they're also still on disk in `~/models/qwen4/`).
4. `docker compose pull && docker compose up -d`, wait for `{"status":"ok"}` (~20 s — model load is mmap-lazy).

## Full teardown (deletes everything this setup created)

```bash
cd ~/models/qwen4 && docker compose down --rmi all
rm -r ~/models/qwen4
```

Then remove the memory note (`~/.claude/projects/-home-amoreno-qwen-setup/memory/qwen4-server-on-omen.md`) and this directory if desired. **Ask the user before deleting files** — the rule in the handoff plan.

## Benchmarked numbers (this machine, RTX 3060 12 GB / i5-12400F / 32 GB RAM since 2026-12-18; the benchmark tables below predate the upgrade except where noted)

| Prompt | Prompt read | Generation |
|---|---|---|
| 59 tok | 107 tok/s | 69.4 tok/s |
| 4,060 tok | 1,034 tok/s | 61.7 tok/s |
| 32,060 tok | 1,031 tok/s | 61.5 tok/s |

Benchmark: `python3 ~/models/qwen4/bench.py` (3 runs per size, medians). Re-run it after any flag change. Per-config results are kept in `~/models/qwen4/bench-results-*.txt`.

### Context-size ladder (tested on this machine; VRAM measured after a full 32k-prompt pass)

| Context | KV cache | VRAM | Generation (short / 4k / 32k prompts) | Verdict |
|---|---|---|---|---|
| 65,536 | q8_0 | 10.9 GB | 69.4 / 61.7 / 61.5 tok/s | works, ~1.4 GB headroom (previous default) |
| 98,304 | q8_0 | 11.5 GB | 63.4 / 65.5 / 60.9 tok/s | works, ~0.8 GB headroom |
| 131,072 | q8_0 | 11.9 GB | — | **do not use**: crash (CUDA OOM) on a 4k-prompt workload |
| 131,072 | q4_0 | 11.5 GB | 66.4 / 65.3 / 62.0 tok/s | works, ~0.8 GB headroom |
| 163,840 | q4_0, `--moe-cache-mib 1536` | — | — | **do not use**: starts, then CUDA OOM on the first decode |
| 163,840 | q4_0, `--moe-cache-mib 1024` | 11.7 GB | 140k prompt: 905 tok/s read, ~45 tok/s write; 163k prompt: 971 / ~52 | **running default** (2026-12-18) — ~0.6 GB headroom, tested at a 163,036-token prompt |

Generation speed is nearly flat across context sizes up to 32k (it drops to ~45–52 tok/s with 140k+ prompts); VRAM is what binds. To switch, edit `-c` (and `-ctk/-ctv` if needed) in `~/models/qwen4/compose.yaml`, then `docker compose up -d` (the container is recreated, ~20 s load). Judge load success by `docker logs qwen4 | grep -c 'cudaMalloc failed'` = 0, not just by health.

## Optimization levers (assessed 2026-12-17; the q4_0 KV + 163,840 context change is now applied)

We're on the diminishing-returns tail of what this 12 GB card can do — the biggest lever on every row is a bigger/faster GPU. Software levers, ranked:

**Throughput (generation tok/s) — hardest:**
1. Trade KV precision for expert cache: `-ctk q4_0 -ctv q4_0` plus raise `--moe-cache-mib` 1536 → ~2800 (frees ~1 GB from KV, keeps more hot experts GPU-resident, fewer RAM round-trips). Expected 5–15%. Needs full bench + vision spot-check + soak before adopting.
2. Deeper speculation: `--spec-draft-n-max 2 → 3` (draft acceptance is already ~76%, so capped upside, ~5–10%).
3. `-ub 4096 -b 4096`: bigger micro-batches; helps prompt read more than generation.
4. IQ2_S quant build: frees ~5 GB → most experts GPU-resident, biggest single gain, but a real quality trade — fallback material, not default material.
5. Hardware ceiling: 35B-A3B on 12 GB at IQ3 is expert-streaming-bound; the 3060's VRAM bandwidth caps this config.

**Latency (TTFT / per-turn overhead):**
1. Prefix caching is already active — repeated Claude Code prefixes are nearly free (`cache_read_input_tokens` in responses); across-turn latency is mostly the new suffix.
2. The `--mmproj` line silently disables `--cache-reuse 256` (multimodal doesn't support it). Removing vision re-enables it and slightly trims TTFT — costs image input.
3. `--load-mode none`: the loader warns CPU-tensor overrides work better without mmap — quick 2-min test.
4. CPU-side streaming is RAM-bandwidth-bound (DDR4 at ~3467 MT/s, 6 cores) — hardware, not tunable.

**Context size:**
- Proven max is 163,840 @ q4_0 KV with `--moe-cache-mib 1024` (see ladder above); do not go higher on 12 GB. Beyond that, the exchange rate is `--moe-cache-mib` ↓ for `-c` ↑ — roughly ~10 tok/s of generation per extra 1,000 tokens of context at current ratios.
- `--image-max-tokens` stays capped at 2116 by default; images spike compute buffers, so wide-context configs have the least room to absorb full-resolution images.

**If running an experiment:** change one flag at a time, save results to `bench-results-<name>.txt`, require zero `cudaMalloc failed` in load logs, and verify vision still works before calling it a win.

**Hardware ceiling note:** the single biggest lever on every row above is a bigger/faster GPU; this box's 12 GB card is what forces the expert-streaming design in the first place. Listed for record only — the build rule was "no purchases."

### Hardware improvement ladder (estimated effects for THIS model + workload)

| Upgrade | What it unlocks | Expected effect |
|---|---|---|
| **Bigger GPU VRAM (e.g. 16 GB class: 4060 Ti 16 GB / 5060 Ti 16 GB)** | Whole 15 GB IQ3 model resident; all hot experts cached on GPU; 131k @ **q8_0** KV without crashing; can raise `-np` for 2 concurrent slots | ~1.3–1.6× throughput; removes the whole expert-streaming dance; crash margin gone |
| **24+ GB GPU (3090 used / 4090 / 5090)** | Everything resident at IQ3, headroom for IQ3_XXS→higher quant (better quality at same speed), MoE cache maxed, huge context | ~2×+ throughput, best quality-per-second tier |
| **Second GPU (any size, multi-GPU tensor split)** | llama.cpp splits layers across cards — +N GB of pooled VRAM for weights/KV/MoE | ~20–50% depending on card size; more cabling/heat, still works over CPU PCIe lanes on this board |
| **System RAM 16 → 32 GB** (done 2026-12-18) | Swap gone entirely (today ~2 GB sits in swap even before the server starts); expert streaming never page-faults | Small if no swap churn (~0–10%); mainly removes the tail-latency spikes |
| **Faster system RAM (DDR4-3200 → 3600+, or DDR4→DDR5 platform)** | CPU-side expert streaming is RAM-bandwidth-bound (~25 GB/s dual-channel now) | ~0–10% throughput; second-order effect only, never worth it alone |
| **Gigabit Ethernet (currently WiFi)** | LAN clients (e.g. Claude Code from another machine) upload big prompts at wire speed | Server inference unchanged; only cuts client-side upload of multi-MB prompts to ~instant |
| **NVMe upgrade** | Model is already on the fastest local disk; load is mmap-lazy (~20 s) | Load time only — nothing at steady state |

Ranked by real-world impact: GPU VRAM class → second GPU → RAM amount → everything else. Note what does **not** help: CPU upgrade (inference isn't CPU-bound here; `-t 6` barely works), disk speed, PSU/cooling beyond stability.

## Alternative model evaluated: Ternary Bonsai 2.5 27B (2026-12-18) — not adopted

PrismML's Ternary Bonsai 2.5 27B (Qwen3.8-27B compressed to 1.76-bit ternary, dense, 262K native context, Apache 2.0, MTP head included) was tested as a possible replacement. Result: **worse than Qwen4 on this 12 GB card on both speed and context.**

Setup tested: `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` (7.9 GB) + `mmproj-Q8_0` (0.6 GB) from `prism-ml/Ternary-Bonsai-2.5-27B-GGUF`, on the same pinned image (build 13409, which already supports the `Q2_0` type; needs ≥ b11556). Flags: `-ngl all -fa on -ctk q4_0 -ctv q4_0 -ub 2048 --spec-type draft-mtp --spec-draft-n-max 3 -np 1`. Files live in `~/models/bonsai/` (own `compose.yaml`, same port 8090, so stop Qwen4 first).

| | Qwen4 (running default) | Bonsai 2.5 27B (Q2_0-mtp) |
|---|---|---|
| Largest context that loads | 163,840 | 65,536 works; 131,072 fails (CUDA OOM loading the mmproj) |
| VRAM at that context | ~11.7 GB | ~10.9 GB (at 65,536) |
| Generation, short / 32k / 62k prompt | ~60 / ~62 / — tok/s | 41 / 35 / 27 tok/s |
| Prompt reading | ~900–1000 tok/s | 442–525 tok/s |

Why it loses: it is a dense model (all ~24B parameters read per token) against Qwen4's ~3B active, and its KV cache per token is much heavier, so the smaller weights (7.9 GB) don't buy more context. Quality was not evaluated here; Bonsai's published agentic numbers (SWE-bench Verified 75.6, tool calling 77.2) are vendor-reported. Bonsai's faster `PTQ1_0` format needs PrismML's llama.cpp fork and was not tried; it could close some of the speed gap. Worth revisiting on a ≥ 24 GB GPU. Raw numbers: `~/models/bonsai/bench-results-bonsai25-q2_0-mtp-65k.txt`.

## RAM upgrade (2026-12-18): 16 → 32 GB

Two 8 GB DDR4 sticks (rated 2400 MT/s base, ran at ~3000 in another machine) were added to the two empty slots (DIMM 2 and 4) of the HP Omen 40L, next to the existing 2×8 GB (rated 3200). The board (max 64 GB) applied its 3467 MT/s setting to **all four** sticks, which is above every stick's rating, so run a memory test (e.g. MemTest86) and drop the speed to 3200 or 3000 in the BIOS if you see crashes or errors. Stability has not yet been verified.

Effect on Qwen4: free RAM went from ~11 to ~26 GiB and swap stopped being used. A 32k-prompt benchmark showed 985 → 1042 tok/s reading and 49.8 → 54.2 tok/s writing, but that is one run each and within run-to-run noise (identical 2k runs varied 47–55 tok/s), so treat it as "no slowdown, maybe a small gain". The main benefit is capacity: ~30 GB models such as Qwen3-Next-80B-A3B (80B total / 3B active) can now be tried with expert offloading.

## Observations & gotchas

- **Draft acceptance is good** (~76% accepted on casual chat), which is what keeps generation at 61–69 tok/s. Don't remove `--spec-type draft-mtp` casually.
- **GPU fit:** ~11.7/12 GB VRAM at `-c 163840` with q4_0 KV and `--moe-cache-mib 1024`. Headroom is ~0.6 GB; if you raise context or add a second user slot (`-np`), expect OOM — the fallbacks are in handoff-plan step 8 (q4_0 KV cache → bigger MoE CPU offload → IQ2_S build).
- **Swap churn (measured before the 2026-12-18 RAM upgrade; swap should now be idle):** avg 66 KiB/s swap-out, zero in most samples; ~2 GB of swap was already in use before this setup. Don't panic about `si` showing non-zero — judge by sustained swap-*out* and by the benchmark, not `si` alone.
- **Model load takes ~20 s** because everything is mmap'd lazily — first request after start may stall briefly while pages fault in.
- **`--cache-reuse 256` is silently disabled** (multimodal doesn't support it) and `--cache-idle-slots` is disabled (needs `--cache-ram`). Harmless, but don't expect KV-reuse savings.
- **Ollama loses the GPU while this runs** (`ollama serve` is a native process here). ComfyUI would be the same. `docker compose down` returns first-come-first-served access.
- **The pinned image:** `ghcr.io/ggml-org/llama.cpp@sha256:025ec789…` (server-cuda13 build). The CUDA 12 fallback digest is baked into the plan at step 4 if the driver can't run CUDA 13.
- **No `--agent` / `--tools` flags, ever** — they'd expose file access over the API.
- Small quirks, no action needed: the handoff plan says `nvcc` is missing — it isn't (CUDA 12.9 is installed); the real download is ~55 GB, not 57 GB, of which the draft shard alone is 39 GB.

## Alternative model: Patriot Nemotron Cascade-3 30B-A3B IQ4_NL (2026-12-22), the long-context option

NVIDIA's Nemotron-Labs-Cascade-3 (31.6B total / ~3B active, hybrid Mamba-2 + 128-expert MoE + only 6 attention layers) as PatriotOSS's `IQ4_NL` GGUF (18.9 GB, 17.6 GiB, OpenMDW-1.1). It meets every expert-offloading criterion above and **runs on our pinned image (build 13409) despite the card asking for >= b13468**. Files and compose live in `~/models/cascade3/` (same port 8090, so stop Qwen4 first). No vision (no mmproj), no draft model.

Flags (running default since 2026-12-22): `-c 262144 -np 1 -t 6 -cram 0 -ngl all -ncmoe 99 --moe-cache-mib 6144 --moe-cache-cpu-share 1.0 -fa on -lm mmap -b 2048 -ub 2048 --jinja`, FP16 KV (no `-ctk/-ctv`; the card advises against quantizing it). Only 6 attention layers, so KV is ~6 KiB/token at FP16 (1.5 GiB at 262k).

**Gotcha:** `-ncmoe N` counts *all 52 layers* (Mamba, MoE and attention), not just the 23 MoE layers. `-ncmoe 30` left about half the experts on the GPU and OOMed at start; use a value >= 52 (we use 99).

**Expert cache matters a lot** (163,840 context): `--moe-cache-mib 3072` gave 47.7 / 47.5 / 45.7 tok/s write (short / 4k / 32k prompt, ~940 read, 7.6 GB VRAM); `6144` gave 61.6 / 60.4 / 56.4 (~1100 read, 10.7 GB). More cache = faster, so context is bought with cache.

### Context ladder (this machine, Cascade-3 IQ4_NL, VRAM after the long test)

| Context | KV | moe-cache | Result | VRAM |
|---|---|---|---|---|
| 163,840 | FP16 | 6144 | 140k prompt: 880 read, 51 write, 130 s | 10.7 GB |
| **262,144** | FP16 | 6144 | **running default.** Short/4k/32k: 62.5 / 60.0 / 58.9 write. 258k prompt: 673 read, 39.5 write, 386 s | 11.6-11.7 GB (~0.6 GB headroom) |
| 524,288 | FP16 | 4608 | **do not use**: CUDA OOM at start | - |
| 524,288 | q8_0 | 4608 | works: 500k prompt 515 read, **12.9 write**, 980 s (16 min) | 11.5-11.6 GB |
| 1,048,576 | - | - | not tried (native max; q4_0 KV would be ~1.7 GB, but a full prompt would take ~35+ min) | - |

Generation falls off sharply with prompt length (62 -> 51 at 140k -> 39 at 258k -> 13 at 500k), so a bigger window is a capacity option, not a speed one. The 524k config is saved as `~/models/cascade3/compose-524k-q8.yaml.txt` (rename to `compose.yaml` to use; it also has the old 4608 cache). `~/models/cascade3/try.sh CTX CACHE [kv flags]` restarts the server with a given context/cache and prints status, VRAM and CUDA errors.

**Prefix reuse works** despite the Mamba layers: resending a 30k prompt with a different tail re-read only ~2k tokens (cache_n 27,976). Qwen4 reference: 61.5-69 write, ~1030 read, 45 at 140k, max context 163,840.

**Verdict: a good fit when we need more context than Qwen4's 163,840.** At 262,144 it matches Qwen4's short-prompt speed (~60 tok/s) and reads ~1100 tok/s, and a 258k prompt is usable (39.5 tok/s). Trade-offs: no vision (no mmproj), no draft model, third-party quant, and coding/agent quality is untested (a real Claude Code tool-use run was not done). Qwen4 stays the default for everyday work; switch with `docker compose down` in one directory and `up -d` in the other (same port 8090, same API key, so only one at a time). Note `qwen-claude` reads `-c` and the key from `~/models/qwen4/compose.yaml`, so for Cascade-3 set its context/compaction by hand (`--compact-window`) and `ANTHROPIC_MODEL=Cascade3-30B-A3B`. Raw numbers: `~/models/cascade3/bench-results-iq4nl-*.txt`.

## Alternative engine evaluated: LocalMaxxer 0.2.0 (2026-12-24) — not adopted

[LocalMaxxer](https://github.com/LocalMaxxer/LocalMaxxer) is a desktop app (MIT) with its own Rust/Vulkan engine for MoE expert offloading. Its README claims 115 tok/s chat on an RTX 3060; **on this machine it wrote at ~14–15 tok/s**, far below our llama.cpp server.

Tested: its Standard 4-bit model (`ggml-org` Qwen4-35B-A3B `Q4_K_M`, 32.9 GB) plus its turbo drafter, max-speed mode (`LMX_ALLCORES`), 163,840 context. Medians of 3 runs:

| Prompt | LocalMaxxer read / write | Qwen4 on llama.cpp read / write (table above, not re-run) |
|---|---|---|
| ~60 tok | 33 / 15.5 tok/s | 107 / 69.4 tok/s |
| ~4k tok | 177 / 14.1 tok/s | 1,034 / 61.7 tok/s |
| ~32k tok | 171 / 13.8 tok/s (~3 min to first token) | 1,031 / 61.5 tok/s |

- **40,960 context made no real difference** (write 15.2 / 13.9 / 13.7, read 32 / 179 / 174).
- **Default mode was no better** (partial run, 163,840: short prompt 20.5 write / 63 read; two 4k runs 14–16 write / 76–103 read).
- **No API server** in this version ([issue #5](https://github.com/LocalMaxxer/LocalMaxxer/issues/5) asks for one), so it couldn't serve `qwen-claude` or the LAN even if it were fast.
- **Limits of the test:** the engine was driven headlessly by our own script, not through the desktop UI; replies capped at 300 tokens (1,000 in the default-mode run and in our Qwen4 benchmark); 4-bit model vs our IQ3_XXS; answer quality and its 2-bit model not tried.

Kept on disk in `~/models/localmaxxer/` (~32 GB): unpacked release (installer not run, no system changes), models, `download.sh`, `bench.py [context] [default|maxspeed]` (stop Qwen4 first) and raw results (`bench-results-163k-default.txt`, `bench-results-{163840,40960}-maxspeed.txt`). Worth another look only if a later release adds an API and is much faster on this card.

## Alternative model evaluated: Fermion Research Neutrino-2 (2026-12-27) — not adopted

[Neutrino-2](https://www.fermionresearch.com/research/neutrino-2/) is a 26.4B "looped" reasoning model (layers reused per token) in 4.80 GB, built on Inkling-2-Mini, served by `pip install fermion-research` (tested 0.3.42; the package is Apache-2.0 but its KV and kernels ship as compiled binaries; weights under the Fermion Community License 1.1). **It runs well on the 3060, but in this test it was slower and less reliable at coding with tools than Qwen4 on Strata.**

**Coding with tools** (3 small Python tasks × 3 runs per round, scored by hidden tests):

| Setup | Passed |
|---|---|
| Qwen4 on Strata | **15 / 18** (8/9, 7/9) |
| Neutrino-2, `medium` effort (default) | **9 / 18** (3/9 at 131k, 1 slot; 6/9 at 65k, 4 slots) |
| Neutrino-2, `high` effort (65k, 4 slots) | **6 / 9** |

- **It sometimes quit early:** 3 of 27 Neutrino-2 runs ended without writing any file, and one of those claimed "Tests pass (3/3)" without having run them. None of the 18 Strata runs did this.
- **Time for nine tasks, two at once:** Strata 179 s, Neutrino-2 `medium` 246 s, `high` 473 s. `high` also produced about twice the output.
- No malformed tool calls were logged.

**Speed** (131k context, `--kv compact`, one request at a time, medians of 3 runs, 1,000 output tokens):

| Prompt | Neutrino-2 read / write | Qwen4 on Strata read / write (2026-12-24, 204,800 context, not re-run) |
|---|---|---|
| ~60 tok | 348 / 94.1 tok/s | 203 / 131.1 tok/s |
| ~4k tok | 1,769 / 81.2 tok/s | 1,826 / 123.5 tok/s |
| ~32k tok | 1,614 / 63.9 tok/s | 1,797 / 115.8 tok/s |

- **Long prompts:** a fact planted at the top was recalled 3 of 3 times (59,504 tok: write 51.2 tok/s; 126,661 tok, twice: write ~39 tok/s, ~100 s to read).
- **Memory:** ~10.9 GB VRAM after the long tests at 131k; 11.6 GB at 65k with 4 slots.
- **API:** OpenAI-style `/v1/chat/completions` with tools; no image input. No `/v1/messages` is documented, so `qwen-claude` would need a translating proxy.
- **Limits of the test:** small tasks and samples; Claude Code, long multi-turn sessions and larger codebases not tried.

Kept on disk in `~/models/neutrino2/` (4.6 GB, plus the 1.65 GB `neutrino2:0.3.42` image): `compose.yaml` (port 8095, API key in `.env`), `bench.py`, `checks.py`, `agent.py`, `tasks/`, logs and transcripts. To run it again: `cd ~/models/strata && docker compose stop`, then `cd ~/models/neutrino2 && docker compose up -d`. The last coding rounds set `CTX=65k EXTRA="--parallel 4"` in the environment.

## Porting to a new machine (what's machine-specific)

1. **Preconditions:** NVIDIA GPU with `nvidia-smi` working, Docker with `gpus: all` access *without sudo*, ~60 GB disk under `$HOME`, port 8090 free. No `cmake`/`nvcc` needed — everything runs in Docker.
2. **Set `container_name`, port mapping, and `-t` (threads = physical CPU cores)** to the new host. `-c 163840` and `-np 1` match the current config (`qwen-claude` reads them from compose.yaml).
3. **VRAM budget scales the flags:** on 12 GB the defaults (`-ngl all -ncmoe 30 --moe-cache-mib 1024 --moe-cache-cpu-share 0`, q4_0 KV) worked; on a larger GPU you can raise `--moe-cache-mib` or `-c`; on ≤8 GB go straight to the IQ2_S build + q4_0 KV cache and expect roughly half the speed.
4. **Driver/CUDA:** if the CUDA 13 image fails at startup with a driver error, swap in the CUDA 12 digest from handoff-plan step 4.
5. **Re-download and re-verify:** copy `SHA256SUMS` and checksum-verify before first start — never skip it.
6. **Benchmark before claiming done,** and record neighbors first (`docker ps > before.txt`) so you can prove nothing else broke.

## Done criteria (from the handoff plan)

Quality checks pass in step 6, speeds measured at all three prompt sizes, other containers unaffected. If tuned and still under ~50 tok/s, report the real number and stop rather than keep tweaking.
