# Native search optimization: forced-root fast path, sparse TT expansion, legacy MCTS retirement

Date: 2026-10-17 · Base HEAD: `0e8d0d1ab4924c2c48dc0e33c3b1a17cef4b1bad` (uncommitted, separate review)
Scope: native Rust backend (`betachess_native`) + native-only `search/` facade. Production
`settings.json` untouched; `forced_root_fast_path` defaults to **False** in `config.py`.

## 1. Changes

### Phase 2 — forced-root fast path (native)

- `native_core/src/search.rs`: `SearchParams.forced_root_fast_path` (from_dict default false).
  New terminal pre-check before the main loop: a terminal root backs up once
  (`root_visits=1.0`, `root_total=-v`, best=-1) instead of panicking on empty-legal
  `legal[0]`; `best_visited_move` returns the documented -1 sentinel.
  With the flag ON and exactly 1 legal action at the root, `run()` calls
  `expand_forced_root(action)`: structural expansion (sole child, child_priors=[1.0],
  Dirichlet skipped), then `num_reads` clamped to 1 — 1 simulation, 1 NN eval, and the
  root q is a *real backed-up* value (-child_q), not a fabricated estimate.
- Provenance surfaced to Python: `SearchOutput.status`
  ("searched" | "search_skipped_forced_root" | "terminal_root") and `simulations`
  (select-leaf sims actually performed), plus per-run `tt_hits` / `tt_policy_hits`
  counters in the timings dict (counts, not milliseconds; TT `reset` zeroes them each run).
- `config.py`: `MCTSSettings.forced_root_fast_path: bool = False`; default OFF because
  self-play q labels would change semantics (1-simulation q replaces 200-simulation
  q for forced roots — trainer.py:599 blends q into the value target). Enabling needs
  explicit approval.

### Phase 3 — TT-hit reconstruction cost removed

- `native_core/src/search.rs`: `expand()` split into shared `expand_core()`
  (clamp → normalize → noise → fill) + `expand_sparse(actions, raw_priors)`. The TT
  q-hit path in `evaluate_leaf_batch` now calls `expand_sparse` instead of
  re-materializing the dense 4672 vector and re-gathering legal actions
  (search.rs:701-707 at base). Same math (identical clamp/normalize/noise), no RNG
  introduced; the old path allocated O(4672) per hit, the new one is O(legal).
- Result: benchmark medians show TT policy hits serving up to ~96% of simulations
  at forced roots (192/200 at reads=200) with no dense reconstruction.

### Phase 4 — legal-logit normalization: DEFERRED (decision A)

softmax-over-all-4672 then renormalize over legal ≡ softmax over gathered logits
(exact algebra), so the dense conversion is *not* a correctness risk. Softmax(4672)
cost is negligible next to the conv tower. Changing `model.forward`'s contract
(hard-softmax probs already consumed by the trainer loss
`log(clamp_min(1e-8))`, calibrate.py, data_loader) is churn out of scope for this
pass. Blocker recorded here per plan.

### Phase 5 — legacy Python MCTS retired

- Deleted: `search/mcts_legacy.py`, `search/transposition.py` (git rm).
- New: `search/common.py` — backend-agnostic helpers moved verbatim from mcts_legacy
  (`_mcts_params` incl. the fast-path key, `MCTSProfiler`, `profile_section`,
  `should_add_root_noise`, `terminal_value`, `white_result_value`,
  `network_value_to_q`, `select_action_by_temperature`, `save_as_npz`).
- `search/mcts.py`: native-only; `UCT_search` delegates to
  `native_search.uct_search`; `get_policy`/`update_root_node` raise TypeError on
  non-native roots (callers audit: self-play needs searched root q — trainer.py:599 —
  policy labels, subtree reuse via `handle.advance` (25% reuse prob), stats;
  validate_book.py --reads needs root q; arena/play/calibrate/benchmark need move+
  policy; no resignation logic exists anywhere).
- `search/native_search.py`: legacy fallback removed; `resolve_backend` raises
  ValueError on "legacy`, `require_native_backend()` raises RuntimeError with build
  hint (maturin is not installed; `cargo build --release` + manual .pyd copy used).
  Handle exposes `last_status`, `last_simulations`, `last_timings` (per-search).
- `search/__init__.py` re-exports; README table/tree rows and config table updated;
  pyproject per-file-ignores updated (mcts_legacy entry dropped, common.py added).

### Concurrent-work note (do not revert)

Hunk-level ownership audit of the working tree against HEAD (0e8d0d1):

- `native_core/src/board.rs` — entirely the OQ-3 TT-keying session: `eval_key()`
  (repetition key XOR splitmix64-hashed halfmove clock) + 7 of its own tests. Excluded
  from this commit.
- `native_core/src/search.rs` — mixed: this task owns the forced-root fast path,
  status/simulations provenance, sparse TT expansion, terminal sentinel, and TT hit
  counters; the OQ-3 session owns 5 one-line `board.key()`→`board.eval_key()` call-site
  swaps (TT probe x2, TT store, terminal-root store, seed-leaf store). No functional
  dependency of this patch on `eval_key()` (verified: isolated build with `key()` at all
  6 sites, `eval_key`-free, compiles and passes everything below). Committed blob uses
  `key()`; the OQ-3 swap delta therefore stays uncommitted in the working tree for their
  dedicated follow-up commit with `board.rs` (cleanup agent confirmed in
  docs/RECOVERY_WORKSPACE_TASK_FINAL.md it preserves the deletions as-is).
- `native_core/src/lib.rs` and every Python file — this task only.
- The cleanup agent's doc commits on main (1f719e0 `docs/CLEANUP_GATE_B.md`,
  6455f99 `docs/GATE_C_VERIFICATION_PLAN.md`, 5ab74f3 `docs/RECOVERY_WORKSPACE_TASK_FINAL.md`)
  are preserved; nothing of theirs is staged or consumed here. Commit base for this
  task: HEAD `5ab74f3` (its docs commit verified to touch no task file).

Outstanding OQ-3 item (integration blocker for THEM, scoped with evidence): their WIP
cargo test `board::tests::eval_key_halfmove_resets_on_pawn` fails; the test is inside
their `board.rs` delta and does not exist at HEAD, so it cannot be produced by this
task's diff (isolated tree has zero `eval_key` references). Owning session to resolve.

## 2. Benchmark (REPORTS/metrics.csv)

**Correction (2026-10-31):** this benchmark never called `.cuda()`; `ChessNet()`
stayed on CPU and `_make_infer` selected `params[0].device` (CPU). The "CUDA"
wording below is therefore inaccurate, and these Windows rows are CPU rows. A
corrected four-arm benchmark (Windows CPU, WSL CPU, Windows CUDA, WSL CUDA) with
the same checkpoint and matched search work supersedes the old environment
claims; see `REPORTS/tt_clock_fix/WSL_PERF_DIAGNOSTIC.md` and
`REPORTS/tt_clock_fix/benchmark_corrected.json`.

Method: `tools/benchmark_search_fast_path.py`, untrained ChessNet (random weights —
wall time and counters characterize the search loop, not policy quality), batch 16.
Two modes per arm:

- **cold**: fresh handle (fresh tree AND fresh TT) per repeat, no warmup — each row is
  one complete end-to-end search. This is the only mode where "end-to-end" claims apply.
- **warm**: 2 warmup searches on a retained handle, then 12 timed re-searches of the
  same root — measures structural + TT-hit behavior only. Warm rows with `nn_evals=0`
  are TT-cached re-searches and MUST NOT be read as inference speed.

Timer boundaries: `wall_ms` wraps exactly one `handle.search()` call (FEN/move-stack
recovery, pyo3 call including the native run, policy/visit conversions, `root_stats()`).
Excluded: ChessNet construction and CUDA init (one-time, before all arms), handle
construction (`init_ms` column), warmup searches, import cost. Medians over 12 repeats;
GPU contention during the run produced outlier spikes (e.g. `many` cold 200 up to
2.77 s; medians reported).

Counter definitions: `simulations` = select_leaf calls this run (1 under fast path);
`nn_evals` = `inference_count` = number of batched network_inference CALLS (a batch can
hold many leaves; 0 means every reachable leaf was served from q-cache/TT);
`tt_hits` = TT q-probe hits this run (both within-run and cross-run); `tt_policy_hits`
= q hits whose entry also carried stored priors (sparse policy reuse).

Cold medians (end-to-end single search):

| position | legal | reads | fast | med wall (ms) | sims | NN calls | status | best |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| forced | 1 | 200 | off | 381.4 | 200 | 85 | searched | 838 |
| forced | 1 | 200 | on | 10.6 | 1 | 1 | search_skipped_forced_root | 838 |
| forced | 1 | 64 | off | 115.0 | 64 | 27 | searched | 838 |
| forced | 1 | 64 | on | 12.7 | 1 | 1 | search_skipped_forced_root | 838 |
| many | 20 | 200 | — | 1389.6 | 200 | 200 | searched | 494 (adjacent-tie) |
| many | 20 | 64 | — | 210.6 | 64 | 64 | searched | 494 |

Warm medians (structural/TT behavior; same-arm comparisons only):

| position | legal | reads | fast | med wall (ms) | sims | NN calls | tt policy hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| forced | 1 | 200 | off | 54.9 | 200 | 6.5 | 193.5 |
| forced | 1 | 200 | on | 0.02 | 1 | 0.0 | 1.0 |
| forced | 1 | 64 | off | 44.1 | 64 | 6.5 | 57.5 |
| forced | 1 | 64 | on | 0.02 | 1 | 0.0 | 1.0 |

Why the warm fast-path row reads 1 simulation / 0 NN evals / ~0.02 ms: the handle and
TT are retained from the warmup searches. Before any loop work the run finds the root
forced and nonterminal; `expand_forced_root` re-attaches the (already-known) sole child
with one-hot priors; the single select_leaf picks that child, whose q and priors are
already in the TT from the warmups (that is the tt_hits=1 / tt_policy_hits=1 entry), so
`evaluate_leaf_batch` never runs — the q is a cache read, the backup is one add. The
0.02 ms therefore covers: retained-root legality check, structural re-expansion, one
select+probe+backup, one-hot policy assembly, pyo3/ndarray conversions. It excludes —
and must not be presented as — a model inference: one-through-the-net cost is the COLD
fast-path row (~10.6–12.7 ms median with the untrained net on CUDA, dominated by the
single batched forward). Honest claimed speedups: filter, warm cached repeat
~2,700x structural skip (reported for completeness), end-to-end cold first-search
~9–36x depending on budget. No playing-strength claim follows from any of this.

Findings:

- Forced roots, cold end-to-end: fast path ON does 1 select-leaf, exactly 1 NN batch
  call, and backs up a real child-eval q — ~9x–36x wall vs the normal 64/200-read
  search (both arms choosing the sole action 838 = d2xe3; ep-forced fixture action
  2677 covered in tests).
- Exactly-1-behavior verified per cold repeat row: every fast cold row has sim=1 and
  nn=1.0; every warm fast row has sim=1 and nn=0.0 by TT reuse (documented above).
- Multi-move roots: fast flag is a structural no-op (condition `legal.len()==1`);
  budgets unchanged (spec). The warm gap 64→200 (~197→732 ms `many`) with nn 64→187
  shows no regression from the sparse-expansion refactor; within ONE cold `many`
  search 200 sims hit 13 TT entries — that is the path whose per-hit O(4672)
  reconstruction cost the sparse expansion removes.
- Best-action variability across retained-tree repeats (visit ties, zero exploration
  noise, uniform net) is an artifact of re-searching the same root; per-search
  determinism test green; production selection is temperature-scheduled.

## 3. Verification

Isolation protocol (per parallel-agent coordination rule): two binaries, two recorded
runs; each run records the exact .pyd it imported.

- **Isolated task-owned tree** (temp source: HEAD `board.rs` + task `search.rs` with all
  6 `board.key()` sites, `eval_key`-free; separate `target` dir; scratch import dir):
  - `cargo test --release`: 23 passed / 0 failed (base 16 + task-suite 7).
  - Python suites with `PYTHONPATH=<scratch>` importing
    `.../iso_py/betachess_native/betachess_native.pyd` (sha256 `13A4823C9BB227CA5ACC5150C123585FCC126ED1159679E505E5551599DF237B`),
    verified via `betachess_native.__file__`: full suite `tests -q --deselect <pre-existing columnar failure>`
    → **485 passed, 6 skipped, 7 failed** — the same 7 dataset/env failures previously
    bisected as failing at clean HEAD (temporary `git stash push -u` of the working tree,
    re-run at HEAD, `git stash pop` restore).
- **Combined integration binary** (installed site-packages copy, sha256
  `E56EC16777F3408F570C633F50682F76215AF7AF205B6B195E935E73A76B14C6`, path
  `C:\Users\...\site-packages\betachess_native\betachess_native.pyd`, built from the
  shared working tree = task delta + OQ-3 eval_key delta):
  - `cargo test --release` on the shared tree: 29 passed / 1 failed — the single
    failure is the OQ-3-owned `board::tests::eval_key_halfmove_resets_on_pawn`
    (their WIP test inside their `board.rs` delta, nonexistent at HEAD; see §1).
  - Python: 46 passed, 2 skipped (test_native + arena + quality_gate) and the full
    suite result matches the isolated run (485/7 with the same failures).
  - This is an integration result of both deltas together, not proof of either in
    isolation; the isolated run above is the task-owned evidence.
- `python -m ruff check` + `ruff format --check` clean on all touched Python files.
- New native suite `tests/test_native.py` (18 tests): native backend contract,
  forced-root fast path (off=200-sim searched / on=1-sim 1-NN-batch one-hot policy at
  action 838, ep-forced fixture action 2677), terminal-root no-panic (best=-1),
  root-policy contract incl. determinism, cache & advancement (advance-after-forced,
  TT cache-hit re-search), self-play loop (MCTS_self_play, 1 game, 8 reads).

## 4. Artifact inventory

- Modified (this commit): `config.py`, `data_generation/quality_gate.py`,
  `native_core/src/lib.rs`, `native_core/src/search.rs` (task hunks; the 5 eval-key
  call-site swaps stay uncommitted — see §1), `search/__init__.py`, `search/mcts.py`,
  `search/native_search.py`, `tests/test_core.py`, `tests/test_native.py` (rewrite),
  `tests/test_positions_ab.py`, `tools/benchmark_search_quality.py`, `README.md`,
  `pyproject.toml`.
- New (this commit): `search/common.py`, `tools/benchmark_search_fast_path.py`,
  `REPORTS/REPORT.md`, `REPORTS/metrics.csv`.
- Deleted (this commit): `search/mcts_legacy.py`, `search/transposition.py`.
- Excluded (left uncommitted for their owning sessions): `native_core/src/board.rs` —
  the OQ-3 eval_key feature plus the 5 call-site swap lines in task `search.rs`
  (see §1). Cleanup-agent commits already on main (1f719e0, 6455f99) are untouched.

## 5. Rust-only integration audit & status flags

Entry points (`betachess_native` export surface, unchanged by this refactor): free
functions `legal_action_indices`, `encode_board`, `terminal_value`, `replay_terminal_value`,
`replay_encode`, class `UctSearch` with `search` / `advance` / `root_stats`
(position re-rooting happens inside `search` via `set_position`, retained-tree path
preserved). The free functions are consumed by the native-contract test files
(`tests/test_native.py`, `tests/test_arena_audit.py`, `tests/test_quality_gate.py`
parity checks); `UctSearch.search/advance` by the Python facade.

Extension loading: production import resolves to the installed
`site-packages/betachess_native/betachess_native.pyd`; there is no in-repo vendored
fallback. Recorded per-run binary identity in §3. Build path on this machine:
`cargo build --release` + manual DLL→PYD copy (maturin not installed — preserved as
the documented `_NATIVE_BUILD_HINT`).

API consumers verified: `search/mcts.py` (self-play loop: `UCT_search`, policy label,
`handle.advance` subtree reuse, q blend target trainer.py:599), `tools/validate_book.py --reads`
(root q via `total_value`/`number_visits`), arena/play/calibrate/benchmark tools
(move + policy + let the profiler timings flow: calibrate/perf_iteration/
performance_decomposition read `inference_count` and phase seconds — format unchanged).
No resignation logic exists or was added.

Checkpoint compatibility: `ChessNet` module and weight loading untouched; the native
side receives the live torch module through the inference closure — no checkpoint
format or pointer change. `settings.json` untouched (backend=native; fast path off).

Python MCTS retirement: complete — `search/mcts_legacy.py` and `search/transposition.py`
deleted; no code reference remains (README mentions describe history only;
quality_gate.py references are python-chess `_transposition_key`, unrelated).

Genuinely unused dependencies introduced by this task: none. Removed-from-scope
flags: `native_search.uct_search` keeps its `tt=None`/`cfg` dispatch-compat parameters
(deliberate, callers today pass neither).

Status flags:
- Legal-logit normalization: **DEFERRED** (exact-equivalence math; model.forward
  contract churn — see Phase 4 in §1).
- Searched-value caller handling: **COMPLETE** (self-play q blend, book reads,
  arena/eval surfaces verified; root q always a backed-up search result; fast path
  default OFF so existing self-play label semantics are unchanged until approved).
- Subtree reuse: **COMPLETE** (native `advance` preserved exactly, including after a
  forced-root fast-path search; covered by tests).
- Native-only failure behavior: **COMPLETE** (`resolve_backend` ValueError on legacy,
  `require_native_backend` RuntimeError with build hint, terminal roots report
  `status="terminal_root"` + `best=-1` instead of aborting the interpreter).
