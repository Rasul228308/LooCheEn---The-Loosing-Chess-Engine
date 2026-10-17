# Clock-aware native TT fix — task report

Date: 2026-10-17 · Repo root base: `b4ef8a6`

## Commits (each isolated + validated in a separate worktree on its declared base)

| commit | base | files | validation |
|---|---|---|---|
| `b9f3ea2` fix(native): key TT entries by clock-aware eval_key | `b4ef8a6` | board.rs (+125), search.rs (5 call sites, 10 lines) | worktree `cargo test` 31/31; patch SHA256 recorded pre-stage; only task hunks staged (`git apply --cached`), `git diff --cached` inspected = 9 hunks |
| `378cbed` fix(native): subtree-reuse root match clock- and history-aware | `b9f3ea2` | search.rs (+72) | worktree `cargo test` 34/34 |
| `16aee88` test: native-search integration test (Level A) | `c2e1bc8` | new `tests/test_tt_clock_reuse.py` | ruff check+format clean; 5/5 on fixed build |

No binaries/formatting/unrelated files committed; concurrent agents' staged/unstaged
work preserved (index verified clean before each stage; `--only` path commits).

## Extension provenance

- fixed build: wheel from HEAD (`native_core/build.ps1`, release) installed in site-packages
- pre-fix build: wheel from clean worktree `b4ef8a6` (`dist_old`), loaded via PYTHONPATH overlay
  `Temp\opencode\ext_old` (verified `betachess_native.__file__` resolves to the overlay)

## TT unit metrics — both versions measured in one deterministic run
(`board.rs::tests::tt_clock_separation_before_after`, passes = values asserted & observed)

| Scenario | old `key()` | new `eval_key()` |
|---|---|---|
| store clock 0, probe clock 100 | **HIT (incorrect)** | **MISS** |
| store clock 0, probe clock 0 | HIT | HIT |
| probes / hits_q counters | 2 / 2 (1 wrong) | 2 / 1 (0 wrong) |
| repetition identity, clocks 0 vs 50 vs 100 (`key()`) | same | still same |
| same board, different clocks (`eval_key()`) | same (defect) | distinct (0/99/100/149/150/999 all distinct) |

## Subtree-reuse audit (`root_matches`) → fixed in `378cbed`

- Gate accepted **any** replay with the same clock-free key: cross-clock acceptance,
  cross-path acceptance; reused nodes carry clock-dependent priors/q/terminal flags and
  the old path's `key_history`.
- Fix: `eval_key()` equality **and** identical `key_history`. Proven by Rust tests:
  cross-clock reject; transposed-path reject (keys AND eval_keys equal — history check
  alone rejects); exact continuation accepted (Level A `test_exact_continuation…`).
- GHI: path identity of the reuse gate closes cross-path reuse at the boundary; the
  retained tree after an accepted continuation *is* the game's own history.

## Level A — real native search path (`tests/test_tt_clock_reuse.py`)

Mock evaluator: `q = encoder plane 14` (clock), unique per-action priors; clocks 0/60
(below 99/100/150 thresholds); terminal boundary tested separately (98 searched vs 100
terminal_root, same handle after a nonterminal same-placement query).

| test | fixed build | pre-fix `b4ef8a6` |
|---|---|---|
| persistent vs fresh, order A→B | PASS | **FAIL** (q 0.0000 vs 0.2861) |
| persistent vs fresh, order B→A | PASS | **FAIL** (q 0.0000 vs 0.0048) |
| terminal boundary after nonterminal query | PASS | **FAIL** (`searched` != `terminal_root`) |
| same-clock reuse preserved | PASS | PASS |
| exact continuation reuse preserved | PASS | PASS |

Fixed build: 5/5. Pre-fix: 3 failed / 2 passed.

## Level B — matched benchmark (mock evaluator, seed 0, 64 reads, same params)

Raw: `bench_old.json`, `bench_new.json` (script `bench_compare.py`).

| scenario | old `b4ef8a6` | new `378cbed` |
|---|---|---|
| S1 fresh control, all 5 positions | inf 21/21/1/7/30, q/best identical | **identical to old** (no regression) |
| S2 cross-clock step2 (c0→c60) | inf 64, q=+0.0000, ≠ fresh | inf 21, q=+0.2861, **= fresh** |
| S3 same-clock repeat | 21 → 64 inferences (tree reuse) | identical |
| S4 continuation repeat | 30 → 56 inferences (tree reuse) | identical |
| latency | 0.3–2.3 ms | 0.5–2.5 ms |

Notes: `tt_hits` = 0 in every mock scenario (retained trees dive to new frontier
leaves; no transpositions in these short deterministic lines) — same-clock cache
preservation is evidenced by S3/S4 tree-reuse profiles plus the Rust TT unit tests.
TT size is not exposed through the Python API (not measured). Some loss of cache
hits / change in inference counts after the fix is expected and acceptable; S2's
old inf=64 was the *wrong position* being searched, not useful caching.

## Model-handle invalidation inspection (priority-2 follow-up, not in this task)

- Native `UctSearch` holds `infer` + persistent `Search` (TT + tree); **no model
  identity/nonce, no invalidation hook anywhere**. TT is cleared only on
  `set_position`; tree dropped only when the root match fails or `advance` misses.
- Python call sites are safe *by convention*: self-play resets `root = None` per
  game (`mcts.py:270`); eval/arena/tools all pass `root=None`; `NativeSearchHandle`
  binds one net object per handle. The `infer` closure follows in-place
  `load_state_dict`, so a live handle used across a checkpoint reload would silently
  mix weights — no such call pattern found, but no native guard exists either.
- Recommended follow-up: model-generation nonce param → on mismatch, clear TT **and**
  drop the retained tree (clearing only the TT is insufficient). **Implemented at the
  Python boundary instead — see Contract A below (no native invalidation needed).**

## Evaluator-generation binding (Contract A, implemented)

A `NativeSearchHandle` is permanently bound to (a) its original model **object**,
(b) the evaluator configuration captured at creation (training/eval mode,
dtype/device/shape of every registered tensor) and (c) one weight generation.
Cached tree/TT state is never relabelled onto changed weights; a genuine change raises
and requires a fresh handle (`root=None`). A different model object is rejected even
when its weight bytes are identical.

Detection layers (`search/native_search.py`):

- **fast** (per search/advance): identity (`id()`, with the handle holding strong
  references so ids cannot be recycled), metadata and `_version` of the *registered*
  Parameter/buffer objects — microseconds. Covers in-place ops, `load_state_dict`
  (incl. `assign=True` replacement), parameter/buffer object replacement, device/dtype
  migration and mode flips.
- **heavy**: sha256 over names/shapes/dtypes/bytes — once per handle, plus once per
  suspicious fast-signature mismatch. An identical-state reload is accepted only after
  this re-hash; a real change raises before any TT/tree/result reuse.
- Models with mode-sensitive layers (BatchNorm/Dropout) must be in `eval()` mode;
  stateless models freeze their creation-time mode. Any later flip raises.
- **Explicit fallback**: version counters absent (inference tensors) → full content
  hash on every search. **Unsupported/undetected**: `tensor.data`-level writes
  (verified to leave `_version` unchanged), direct storage manipulation, unregistered
  attributes. Concurrent weight mutation from another thread is prohibited; Rust
  inference is synchronous, so queued async-result hazards are N/A.

Tests (`tests/test_evaluator_generation.py`, 11 passing): unchanged-model reuse,
in-place parameter and persistent-buffer updates, parameter replacement at equal
version, identical reload allowed after verification, different object rejected,
mode flip rejected, eval-mode requirement for mode-sensitive models, version-counter
fallback, fresh-B equivalence, no cross-generation state inheritance.

Overhead (ChessNet, 166 registered tensors, CPU): one-time fingerprint **26.0 ms**;
steady-state guard **0.51 ms median / 0.59 ms mean** per search (max 7.1 ms; one 33 ms
scheduler/GC outlier). Instrumented-tree searches dominate this; GPU nets pay one
device→host transfer only at creation/re-hash.


## Pre-existing failures — baseline confirmation

The 8 failing Python tests were reproduced **on baseline `b4ef8a6`** in a clean
worktree (8 failed / 16 passed): missing gitignored `datasets/*.jsonl`, `np.int8` vs
`'selfplay'` schema, p3a regeneration guards. Classification upgraded from
"apparently unrelated" to **pre-existing (reproduced on baseline)**.

Measured at `35b77a5` (before Contract A): **514 passed, 8 failed, 6 skipped**.
Measured at `ee35fc5` + Contract A: **531 passed, 8 failed, 6 skipped** (+11 Contract A
tests, +6 from concurrent storage commits). Failure IDs are unchanged:

1. `test_columnar.py::FromColumnsTests::test_from_columns_tensor_contract` (schema)
2. `test_core.py::TrainingDataTests::test_old_selfplay_rows_remain_dataset_compatible`
3. `test_models.py::ExistingTestSuite::test_run_existing_tests` (inner suite)
4. `test_p3a_regeneration.py::TestRunAllTests::test_main_run_all_executes_all_legs`
5. `test_p3a_regeneration.py::TestRunAllTests::test_incomplete_guard_raises`
6. `test_p3a_regeneration.py::TestRunAllTests::test_allow_incomplete_permits_partial`
7. `test_phase26.py::TestTiltTests::test_observed_cohort_support_is_degenerate`
8. `test_phase26.py::TestTiltTests::test_conditional_composition_preserved`
   (7-8: missing `datasets/shadow_sprt_validation.jsonl` / `book_positions.jsonl`)

Skipped (6): `test_arena_audit.py:128,145` (iter23 checkpoint absent);
`test_watkins_book.py:43,53,68` (`e3c6.done` absent), `:78` (`g3_a5.book` absent).
`cargo test` 34/34 unchanged (no Rust edits in this stage); ruff check/format clean.

## Stage closure

- `b9f3ea2` (clock-aware `eval_key`), `378cbed` (subtree-reuse history match),
  `16aee88` (Level A tests) verified as ancestors of `main`; not amended or squashed.
- Extension provenance: installed wheel was built at `378cbed`; Rust sources are
  unchanged since (`native_core` untouched by Contract A) — Contract A is Python-only,
  so no rebuild was required. Installed pyd
  `betachess_native.pyd` sha256 `18331094d4f072ac9e140005d9a9d37460424b533db5a21dcec2470bff0411e5`.
  The three commits and Contract A are independent.

## TT/terminal residual-GHI audit (identify only; not fixed here)

- TT probe/store key is `eval_key` (placement + turn + ep + clock) and the payload
  holds backed-up q, including terminal values. `terminal_value` is history-free for
  variant wins, insufficient material, stalemate, 75-move (clock in key) and the
  fifty-move claim (clock in key), but **`is_repetition(5)` and
  `can_claim_threefold` read `key_history`**. A repetition-adjudicated draw stored
  under `eval_key` can therefore be returned to a *different within-run path* with the
  same placement+clock but without that repetition history. Backed-up non-terminal q
  values are likewise history-influenced (they reflect explored repetition lines).
- Scope: `set_position` clears the TT, so this is confined to same-run transpositions
  and same-path reruns — the retained-tree gate (`378cbed`) already blocks cross-path
  tree reuse. Not fixed: proposed below, requires approval.

## Design note — reuse fragmentation (structural, one page)

What the caches do and do not share:

- Encoder input planes: 0-11 piece placement, 12 turn, 13 mandatory-capture indicator,
  14 `min(halfmove/100, 1)` (exact below 1.0, clipped at ≥100), 15 ep square. No
  repetition/history planes.
- TT key = `eval_key` (placement, turn, ep, clock); TT share scope = **one root
  search**: `set_position` clears the TT, and retained-tree continuations reuse it
  only along an accepted root match (`eval_key` + identical `key_history`).
- Raw priors are already shared across differing histories whenever the complete
  encoded input matches; backed-up values are history-influenced (see audit).

Structural sample (python-chess, antichess; **not** a native cache measurement):

- Constructed 4-ply shuffle line ×3 (13 positions): 4 distinct board-only keys,
  15 board-duplicate pairs — **all 15 differ in clock** (clocks spaced by 4);
  0 same-board+same-clock repeats. `eval_key` yields 13 distinct keys.
- Random 300-ply-cap game (seed 0, 64 plies to terminal): 64 positions, 0 duplicates.
- Reading: within a monotone-clock line, board-only duplicates *are* the cross-clock
  class the clock fix addressed; same-position+same-clock recurrences require a true
  transposition (converging move orders), not observed here and not measurable from
  FENs alone. Actual repeated requests per TT lifetime, subtree rejections and TT
  hit savings require instrumented native counters — out of scope for this task.
- Do not change encoding or relax reuse; a fragmentation/bucketing experiment is
  proposed below and remains unexecuted.

## Proposals (unexecuted; each needs explicit approval)

**Proposal A — history-tagged TT payload.** Skip TT storage for values whose
adjudication used `key_history` (repetition terminals) and/or tag entries as
history-sensitive so they are never served across paths. Hypothesis: closes the
residual within-run GHI window without changing the key or encoding. Method:
instrumented runs comparing q/policy on constructed transpositions, eval parity on a
fixed suite, TT hit-rate delta; falsified if hit-rate cost is material or the window
is unobservable in games. Cost/risk: slightly lower TT hit rate; no strength claim.

**Proposal B — generation/history-tagged persistent TT across `set_position`.**
Retain TT entries across position jumps only when tagged with the same evaluator
generation and an identical history signature. Hypothesis: recover cross-move cache
value currently destroyed by `set_position`; benefit is bounded by the structural
duplication measured above (possibly small). Method: measured native
`tt_hits`/`tt_policy_hits` with/without tagged persistence, paired eval parity, memory
cap. Falsified if transposition hit gain is near zero or parity breaks. Requires a
native patch and approval; must not touch production pointers.


## Explicitly not run (needs separate approval)

Training, self-play generation, strength arena, production-pointer changes,
color-mirror normalization, Python-search optimization. Proposed next (separately):
matched same-weights arena (paired positions, swapped colors, fixed budget) once the
pipeline adopts these commits — correctness ≠ strength; CI over zero = "no
demonstrated strength change", not "fix unnecessary".
