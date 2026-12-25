# CLAUDE.md

This repo is documentation only — no build, tests, or runtime code. The deliverables are `README.md` (current state, distilled), `qwen4-35b-llamacpp-setup-plan.md` (full handoff plan with every command), and `qwen-claude` (launcher script, symlinked to `~/models/qwen4` and `~/.local/bin`).

## Where the real artifacts live

The setup itself is not in this repo:

- `~/models/qwen4/` — model files, `compose.yaml`, `bench.py`, `SHA256SUMS`
- `~/models/cascade3/` — Cascade-3 262k-context alternative (same port 8090; only one server runs at a time)
- `~/models/bonsai/` — Bonsai 2.5 27B evaluation (not adopted)

Read the README before changing anything about the server; it records the current flags, benchmark numbers, and the context ladders.

## Working rules for this setup

- **Ask the user before deleting any files** (standing rule from the handoff plan).
- **Never add `--agent` or `--tools` flags** to the server — they'd expose file access over the API.
- Judge container load success by `docker logs qwen4 | grep -c 'cudaMalloc failed'` being 0, not just by the health endpoint.
- Bench before claiming done: `python3 ~/models/qwen4/bench.py` at all three prompt sizes; save results to `~/models/qwen4/bench-results-<name>.txt`. If a tuned config lands under ~50 tok/s, report the real number and stop.
- Change one flag at a time; after any flag change re-bench and spot-check vision before calling it a win.
- Don't remove `--spec-type draft-mtp` casually (draft acceptance ~76% is what keeps generation fast).

## Key facts

- Host: "omen", RTX 3060 12 GB, i5-12400F, 32 GB DDR4. Server: `http://127.0.0.1:8090` (key-protected; key in `compose.yaml`). Does not auto-start after reboot (`restart: "no"` is deliberate).
- Current default (2026-12-24): the same model files served by **Strata** (`~/models/strata/`, context 204,800, q4_0 KV, container `strata`); benchmark with `bench-strata.py` there (needs `API_KEY` from `.env`).
- llama.cpp fallback: Qwen4-35B-A3B IQ3_XXS, `-c 163840`, q4_0 KV, `--moe-cache-mib 1024`, ~11.7/12 GB VRAM. Context ceiling for llama.cpp on 12 GB is 163,840 — do not go higher.
- Cascade-3 (262,144 context) is the long-context option; trade-offs and switch procedure are in the README.
- Keep README edits truthful and dated — it's a handoff document, and stale numbers here have already misled a rebuild once.