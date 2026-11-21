# AGENT_STATE (single source of resumable state)

Updated: 2026-11-21. Git root: `/home/youpiter/work/betachess`.
This file replaces long chat memory. Update it at the end of every phase.

## Current phase

- Phase 0 (opencode setup slim): DONE, awaiting commit + user gate.
- Phase 1 (re-verify facts): not started. Gate: `GO PHASE 1`.
- Phase 2 (decision sheet): not started. Gate: `GO PHASE 2`.
- Phase 3 (pool audit + fill): not started. Gate: `GO PHASE 3`, then
  `APPROVE DOWNLOADS <months>`.
- Training: forbidden until separate explicit approval. No training has run.

## Hard-rule reminders

A1 no run/push/delete/promotion without written approval. A2 files stay in repo. A3
do-not-touch: `tools/diagnostics_orchestrator.py`, its tests,
`docs/diagnostics_orchestrator_gaps.md`, `config.py`, `tools/README.md`.
A10 never move/overwrite iter235, iter1/2/3, production iter236.

## Decisions register (D1-D14, all status "proposed")

| ID | Decision | Proposed default | Status |
|----|----------|------------------|--------|
| D1 | legal_mass_lambda | 1.0 if masked CE within 0.005 of lambda=0.1 AND legal mass >= 0.99; else 0.1 (provisional) | proposed |
| D2 | row split / no validation | train_fraction 1.0, no early stop/EMA/best-val, save last only, test steps==ceil(rows/256) | proposed |
| D3 | tripwire + fixed probe | 20k seeded decision rows, every 5k steps, log-only abort rule | proposed |
| D4 | non-finite grads | AMP skip counted/logged, hard stop only after 20 consecutive | proposed |
| D5 | resume correctness | restore CUDA RNG, sampler index offset, save every 1k keep last 2 (format change) | proposed |
| D6 | pool sampling | memmap all admitted train shards, uniform w/o replacement, seed base+pass, 2-pass + board-key cap 100 | proposed |
| D7 | optimiser | 3e-4 constant after 250-step warmup, AdamW wd 0.01, clip 1.0, batch 256, AMP | proposed |
| D8 | run length | 2*pool_rows/256 rounded down to 1000 steps | proposed |
| D9 | arena/SPRT standard | 200 games/100 openings, tau 0.5, 400 reads, Wilson CI over pairs, SPRT 0-20 Elo | proposed |
| D10 | tests | update test_models to log-prob contract; report other 5 failures | proposed |
| D11 | delete 7 root scripts | only after byte-identical P1 reproduction + integrity tests | proposed |
| D12 | pool tiers | A=P1, B=P1+verified months, C=12 months; largest tier with >=20 GB free | proposed |
| D13 | download verification | `zstd -t` (or python zstandard) + Content-Length + recorded sha256 | proposed |
| D14 | rating rule | reuse P1 selector exactly (mover-based >=1500), share mover<1500 reported | proposed |

No decision is approved. Only user approval messages change status.

## Artifact register

Phase 0 measurements (all `unverified` as token estimates; bytes are exact):

| Artifact | Value | Source |
|----------|-------|--------|
| fixed instruction blobs (this session) | 8,057 B total (~2,014 tok est.) | opencode.db `instruction_blob`, log `diagnostics/logs/p0_blobs.log` |
| + tool catalog blob | 5,434 B | `diagnostics/logs/p0_blobs.log:1` |
| + skills lists | 1,720 B (caveman 994, opencode 726) | `p0_blobs.log:2-3` |
| + global AGENTS.md | 414 B (file 335 B) | `p0_blobs.log:4` |
| + env/date blocks | 285 B + 17 B | `p0_blobs.log:5,6` |
| project `AGENTS.md` (git root) | 2.4 KB, 49 lines, loaded only when session dir is repo | `AGENTS.md`, `opencode debug config` |
| `_project_support/AGENTS.md` | 33,084 B, 644 lines, NOT loaded | `wc -lc` |
| `docs/agent/low_token_protocol.md` | 3,898 B, removed from instructions | `wc -lc` |
| global `~/.config/opencode/AGENTS.md` | 335 B, loaded every request | `wc -lc` |
| opencode version | v2.2.5 | `opencode --version` |
| MCP servers | none configured | `opencode mcp list` |
| plugins | opencode-dcp 3.2.0, orchestration-guard, rtk | `opencode plugin list` |

Checkpoint facts (to be verified in Phase 1; currently agent-reported only):
iter235 11,053,775 B sha256 `b20d78c1...a49d88`; iter236 reported 11,054,055 B
(differs by 280 B) - UNVERIFIED.

## Open questions

1. Session working directory is `/home/youpiter/work`, so the project
   `opencode.json`/`AGENTS.md` are NOT loaded. Start sessions in the repo root for the
   config to take effect.
2. Project config previously carried `compaction.tail_turns`, which v2.2.5 does not
   support (silently dropped). Replaced by `keep.tokens` + `buffer`.
3. Skill `caveman` exists twice (global and `.opencode/skills/caveman`), identical bytes.
4. 13 failing tests: classification belongs to Phase 1.13.
5. Whether `iter236` is production pointer target: Phase 1.3.
