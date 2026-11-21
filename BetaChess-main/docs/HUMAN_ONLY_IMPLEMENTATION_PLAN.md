# Human-Only Run — Implementation Plan (Phase B)

Status: proposed. No training, smoke, or long run starts until the guide approves.

Base weights: `model_data/current_net_b8c128_iter235.pth.tar` (sha256
`b20d78c14799cdb31a1bf33831d4823603985d7f9ef64abae65d8c4738a49d88`).
Architecture: b8c128 (num_residual_blocks 8, conv_channels 128, se_channels 16,
policy_channels 32, value_fc_size 64, moves_left_fc_size 64), 2,748,385 params.
This differs from `config.py` b12c256 defaults; the run must build the b8c128
net explicitly and must not edit `config.py` (concurrent work).

Pool capacity: 2,748,385 rows (equal to parameter count, LC0-style).

## Encoding-version tag

King-promotion remap (planes 56/57/58) is now the canonical encoding. Tag every
new checkpoint and reject mismatches on resume.

- `encoding.py`: add `ENCODING_VERSION = 1` (single source of truth).
- `checkpoint.py::save_model_checkpoint`: write top-level `encoding_version`.
- `checkpoint.py::load_model_checkpoint`: if the checkpoint carries
  `encoding_version` and it differs from `ENCODING_VERSION`, return `False`
  (reject). A legacy checkpoint with no tag is allowed only as an initial base
  (iter235) and is logged as pre-tag.
- `checkpoint.py::_save_crash_checkpoint`: store `encoding_version`.
- `checkpoint.py::_load_crash_checkpoint`: require an exact match; on mismatch
  delete the crash checkpoint and return `None` (fail closed).

## Row schema change for legal-masked CE

`ColumnarData` and the sparse batch gain an optional legal-action mask CSR:
`legal_indices` (sum-of-legal int64) and `legal_row_ptr` (N+1 int64). The mask
is absent for legacy self-play/book rows (loss falls back to plain sparse CE)
and present for human rows (legal-masked CE). Batch tuple grows from 12 to 14
fields when a legal mask is present.

`loss.py` adds `legal_masked_policy_ce(target_csr, policy_pred, legal_indices,
legal_row_ptr)`: per row, `- (p[played] - logsumexp_{a in legal} p[a])` (one-hot
target). `ChessLoss.forward` takes an optional legal mask and uses it when both
the mask is non-empty and `t.legal_masked_policy` is enabled.

## Items

1. Human source allowlist in the real trainer: a `source_allowlist` (default
   `["human"]`) gates every training row; non-allowlisted sources are dropped
   before the loss. Tripwire: if a forbidden source reaches the batch, stop.
2. Legal-masked policy CE + source-normalized value CE behind
   `t.legal_masked_policy` / `t.source_normalized_value` flags. Weights from the
   register (policy 1.5, value 0.5, lambda_h 0.035).
3. Game pool with configurable capacity (default 2,748,385), uniform sampling,
   eviction. Capacity is now >= the corpus, so eviction is dormant but tested.
4. Constant LR with an optional short step-based warmup. Proposed warmup length:
   250 optimizer steps (documented; register as proposed).
5. Checkpoints every iteration plus milestones; resume restores model,
   optimizer, step, RNG state, sampler position, and manifest identity
   (extend `_save_crash_checkpoint` / `_load_crash_checkpoint`).
6. Cheap telemetry per N steps: raw/weighted head losses, pre-clip grad norm,
   LR, throughput, stage timings, device, king-promotion probability.
7. Tripwires. Hard stops: non-finite values, device mismatch, forbidden source,
   resume mismatch. Threshold tripwires derived from first-steps statistics.

## Fast checks (< 15 min)

- Targets legal and decodable across the full prepared set.
- WDL sign on known cases; analytic loss equals trainer output on one batch.
- Allowlist: 1,000 batches contain only human rows.
- Config dump: first/last LR, weight decay, clip, device, source list.
- 20-step overfit on one batch; save then resume; next-step loss matches.
- Inject NaN: the run halts and saves. Measure 50-step throughput.

No validation loops. A fixed 10,000-row probe is evaluated at each checkpoint.

## Run plan (proposed, pending measured throughput)

Iteration size and count are proposed after the 50-step throughput check. The
long run does not start until the guide approves.

## Data path (2026-11-21): uint8 memmap shards

The in-RAM loader was replaced after two OOM kills. The pool is now a
read-only memmap of compact uint8 shards, so the resident set stays near the
batch/worker window instead of the full corpus. See
`docs/HUMAN_ONLY_SHARD_PIPELINE.md` for the exact build/open/serve pipeline
and `docs/HUMAN_ONLY_MEMORY_POLICY.md` for preflight/watchdog/`.wslconfig`.
`build_shards_p1.py` builds the cache once; `run_iter1.py` opens it in
seconds.
