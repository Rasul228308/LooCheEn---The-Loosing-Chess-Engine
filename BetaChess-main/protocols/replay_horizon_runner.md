# Replay-horizon AB runner (prelaunch integration)

Status: **EXECUTED — see `protocols/replay_horizon_c20_result.md`.** The prepared
experiment ran to completion (20/20 transitions, `run_verified`); endpoint
evaluation resolved in favor of the control (legacy replay). No production change.

## 1. Purpose

Make the isolated AB runner give each arm its own immutable replay configuration
overlay so the pre-registered replay-horizon experiment can be prepared
reproducibly:

- control: legacy replay, `max_replay_positions=15000`
- candidate: generation-aware replay, `max_replay_positions=244496`,
  `replay_recent_generation_count=4`, hard ceiling `250000`, seed `7`

Everything else is frozen (all-position sampling, anchor, architecture, games,
reads, source mix/weights, curriculum, epochs, LR, optimizer, batch/accumulation,
loss weights, evaluators, book endpoint, and all seeds except the declared
replay-selection seed).

## 2. Generation-count semantics (resolved)

Observed discrepancy: the contract documented "4 generations" while an earlier
preflight reported 5 used.

Resolution (option **B was wrong; the correct rule is the unambiguous "total
directories including the newest"**):

- `replay_recent_generation_count = N` means the N most recent `datasets/iterK`
  directories **including the newest**. `N=4` => the newest generation plus the 3
  preceding directories.
- The earlier "244,496 rows / 5 generations" figure came from the preflight's
  8-generation capacity scan, which let the 244,496 cap bind across a **partial
  fifth** generation. It was a capacity-label scenario, not the configured policy.
- At the configured `replay_recent_generation_count=4`, the candidate selects the
  4 newest generations (iters 255–252) = **243,629 rows**; the 244,496 cap does
  **not** bind at this count.
- The field was renamed from the ambiguous `replay_generation_horizon` to
  `replay_recent_generation_count`; code, tests, preflight labels, and docs now
  use one convention. No bare "horizon" field remains.

Evidence: `diagnostics/replay_capacity_preflight/activation_preflight_2026-09-20_gc4/`
`recommended_large_replay_capacity.json` -> `configured_candidate`
(`generation_count=4`, `generations_used=4`, `selected_rows=243629`,
`deduped_rows=241913`, `est_columnar_mb=983.1`).

## 3. Runner and artifact layout

Runner: `tools/run_replay_horizon_ab.py` (commands: `prepare`, `verify`,
`status`, `run`). Overlay machinery: `tools/replay_arm_config.py` (pure + fs,
tested by `tests/test_replay_arm_config.py` and `tests/test_run_replay_horizon_ab.py`).

Base `settings.json` is read-only and identical across arms. Each arm receives an
overlay containing only replay keys; the resolved settings are written as the
arm's live `settings.json` with `os.replace` (never an in-place write through a
mirroring hardlink), hashed, and recorded.

```
experiments/position_sampling_ab_large_replay_c20_audited/
  experiment_manifest.json
  inputs_manifest.json
  config_diff_allowlist.json
  control/    arm_manifest.json replay_overlay.json resolved_settings.json settings.json verification/
  candidate/  arm_manifest.json replay_overlay.json resolved_settings.json settings.json verification/
```

## 4. Fail-closed checks

`verify` (and `run`) fail closed if: a resolved/overlay hash differs from the
manifest; control enables generation-aware replay; candidate does not; control
cap != 15000; candidate cap != 244496; candidate hard cap != 250000; candidate
uses an undeclared fallback; the control/candidate config diff contains any
non-replay field; the anchor hash changed; production `settings.json` changed;
frozen inputs changed; or an arm's live `settings.json` no longer matches its
resolved settings. `run` also requires the driver-owned gradient-audit preflight.

## 5. Prepared run (review snapshot)

- run_id: `large_replay_c20_audited`
- code revision: `c69ec22a837eefe31d54f5bf8cf1fffe844bde81`
- anchor: `dda0428a2320b2f721fd386c703a124b379c9bd3493c52f5e45def4f30389e49`
- production settings sha256: `ec10c8acc55b921d…` (unchanged)
- recipe: `start_global=236`, `inherited_depths=20`, `depths=30`,
  `games=1000`, `max_positions=250000`
- pending: depths 21–30 per arm (global iterations 256–265) = 20 steps
- config diff: only replay fields (`only_allowed=true`)
- verified: `[replay-ab verify] OK` (per-arm configs, anchor, inputs, production)
- tracked snapshot: `protocols/large_replay_experiment_manifest.json`

## 6. Resource envelope (from measured preflight)

- 2 arms x 10 iterations ≈ 3–5 hours (≈8–14 min/iteration observed)
- candidate replay add-on ≈ 8 s load+dedup and ≈987 MB ColumnarData RAM
- hard ceiling 250,000 rows; candidate effective 243,629 rows at count=4

## 7. Exact launch plan (NOT executed)

```
# 1. re-verify immediately before launch (read-only)
python tools/run_replay_horizon_ab.py verify --exp experiments/position_sampling_ab_large_replay_c20_audited

# 2. launch both arms (interleaved depths 21-30) — REQUIRES SEPARATE APPROVAL
python tools/run_replay_horizon_ab.py run --exp experiments/position_sampling_ab_large_replay_c20_audited

# 3. endpoint evaluation (separate approval)
python tools/run_positions_ab.py eval --exp experiments/position_sampling_ab_large_replay_c20_audited
```

`run` begins with the gradient-audit preflight and the automatic paired-depth
audit gate; it will not start without them.

## 8. c20 integrity note (unchanged)

The earlier c20 `solved_val` mtime-only warning is preserved and not suppressed.
This runner integration does not touch `datasets/`, `model_data/`, forensic
artifacts, or the c20 experiment inputs. Content identity of c20 inputs is still
not proven.

## 9. Decision

**COMPLETED.** The run executed all 20 transitions with no hard failure; the
pre-registered endpoint favored the control. Result and required decision:
`protocols/replay_horizon_c20_result.md`. No production adoption; separate
explicit approval required for any production replay-policy change.
