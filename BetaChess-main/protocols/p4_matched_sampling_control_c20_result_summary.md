# c20 Matched Sampling-Control Experiment Result Summary

**Generated (UTC):** 2026-09-19T20:30:54.227361+00:00

---

## Experiment Identity

- **Experiment ID:** position_sample_40_ab_control_10iter
- **Extension:** c11-c20 matched sampling control
- **Protocol:** protocols/p4_matched_sampling_control_extension_c20.json
- **Shared anchor:** possampling_ab_control_10iter_anchor_ed1a4c6447b7.pth.tar

## c20 Endpoint Hashes

| Arm | c20 endpoint | Status |
|-----|-------------|--------|
| sample40_evenly_spaced | N/A | c11-c20 never launched |
| control_all_positions | N/A | c11-c20 never launched |

**c10 endpoint hashes (last completed):**
- sample40_evenly_spaced: E80D35567F0016E3A0D9FC266683B6B02AE61D74F9CCE0EF006EF85D6940AE97
- control_all_positions: A20B9C9B89482C1872159BE667E682D0D0182A7B9B25A06E9F975D3834FB2EE6

## Shared Anchor Hash

ED1A4C6447B76338BA2DBB8AEE18796858BCDC6B3E0E4A60D00F95D16BA4398B (verified)

## Recipe Identity

Matchedsampling control: 1000 games/iteration, 300 reads, 6 epochs, lr=0.002, shadow promotion.
- sample40 arm: BETACHESS_MAX_POSITIONS_PER_GAME=40, sampling_mode=evenly_spaced_v1
- control arm: BETACHESS_MAX_POSITIONS_PER_GAME=0, sampling_mode=all_plies

## c20 Classification

**BLOCKED_INCONSISTENT_STATE**

The c1-c10 depths completed and verified successfully for both arms.
The c11-c20 extension was preflighted (ALL 10 CHECKS PASSED) and authorized on 2026-09-18.
However, the c11-c20 continuation was **never launched**.

The run.pid (3864) is stale from the c1-c10 driver process.
No active or recoverable continuation process exists.

This is NOT a hard operational failure. It is a blocked/never-started extension state.

## Bootstrap Results

Not available - c20 endpoints do not exist.

## Suite/Holdout Summary

Not available - c20 endpoints do not exist.

## Sampling/Replay Provenance Status

- c1-c10 replay provenance: present in arm directories
- c11-c20: absent (never executed)

## Gradient/Activation Summary

- Gradient audit files: present for c1-c10 (iter 236-245) for both arms
- c11-c20 gradient audit: absent
- Activation probes: frozen, evaluated at c10 endpoint only

## Performance Summary

c1-c10 performance decomposition exists at diagnostics/runs/p4_perf_decomposition/.
c11-c20 performance data: not available.

## No-Arena / No-Adoption Statement

No arena evaluation performed.
No adoption.
No promotion.
No checkpoint pointer update.
No replay sweep.
No bot-data import.
No adaptivesampling experiment.
No architecture scaling.
No speed optimization implementation.
No follow-on training run launched.

## Exact Next Recommendation

DECISION_REVIEW_REQUIRED.

The c11-c20 extension was never started. Options for human decision:

1. **Launch c11-c20** via existing matched-control driver from verified c10 endpoint states, using the exact pre-registered recipe. Only if scientific value justifies the compute cost.

2. **Analyze c1-c10 as a 10-depth matched-control experiment.** The c1-c10 data is intact and verified. The c10 endpoints show different value-class tradeoffs between arms.

3. **Close experiment without c11-c20.** The c1-c10 data is preserved for future analysis.

---

## Production Verification

- Production settings.json: UNCHANGED
- log_activations: NOT_SET in production (activation logging not globally enabled)
- Anchor checkpoint: VERIFIED (hash matches)
- c10 output checkpoints: VERIFIED (hashes match extension manifest)
- Production checkpoint pointers: UNCHANGED
- Baseline pointers: UNCHANGED
- Input manifest: FROZEN

## Artifact Locations

- Status report: experiments/position_sampling_ab_control_10iter/extension_c20/STATUS_REPORT.md
- Failure report (md): experiments/position_sampling_ab_control_10iter/extension_c20/FAILED_BLOCKED_INCONSISTENT_STATE.md
- Failure report (json): experiments/position_sampling_ab_control_10iter/extension_c20/FAILED_BLOCKED_INCONSISTENT_STATE.json
- Protocol result summary (json): protocols/p4_matched_sampling_control_c20_result_summary.json
- c1-c10 history: experiments/position_sampling_ab_control_10iter/history.jsonl
- c1-c10 gradient audit (sample40): experiments/position_sampling_ab_control_10iter/gradient_audit_sample40_evenly_spaced.jsonl
- c1-c10 gradient audit (control): experiments/position_sampling_ab_control_10iter/gradient_audit_control_all_positions.jsonl
- Extension manifest: experiments/position_sampling_ab_control_10iter/extension_c20/extension_manifest.json
- Preflight verification: experiments/position_sampling_ab_control_10iter/extension_c20/preflight_verification.md
