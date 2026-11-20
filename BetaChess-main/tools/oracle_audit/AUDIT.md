# Watkins / Proof / Tablebase Audit and Value-Only Contract

Date: 2026-11-01
Revision: corrected after review. Supersedes the earlier audit; fixture and
source hashes are preserved.

Approval status: **NOT APPROVED for oracle training**.

Status: audit, fixture, inventory, and contract only. No full-corpus
extraction, no oracle training rows, no training run, no production change.

## 0. Correction summary

The prior audit had five substantive defects. This revision fixes them:

1. **Quota modes were incompatible.** A 10% batch quota, one-row-per-family
   cap, 20% window cap, and one-family pilot cannot all hold. They are split
   into a single-family smoke mode and a multi-family mode with feasibility
   checks.
2. **History identity was only a string.** `"proof_path"` is a category, not
   an identity. The contract now requires `ruleset_id`, board key, history
   scope, exact history digest/prolog hash, path/game id, and halfmove clock.
   Missing fields fail closed as `INSUFFICIENT_CONTEXT`.
3. **Repetition detection used full FEN.** Full FEN includes move counters, so
   a repeated board could evade detection. Repetition now uses FEN fields 1-4
   and seeds the initial position. A real reversible cycle is tested.
4. **The global connected-component split could collapse all opening
   families.** Components are now measured, not used as the default split.
   Unseen-family and unseen-state evaluations are separate.
5. **The `g3` books were treated too close to worthless.** `.book` content is
   not a proof-tree format, but it is candidate mathematical content. It is
   now inventoried and given a certificate/dependency-closure path; bare
   solved flags are still not exact WDL.

The arithmetic from the prior audit that checks out remains: 337 + 325 + 634
= 1,296 flagged derived rows; 3,287 listed source rows + 76 others = 3,363;
and the `e3c6` full-tree counts sum to 2,168,148.

## 1. Artifact inventory

`inventory.json` is the machine-readable full artifact inventory. It covers
all 82 `.book` files and all reviewed proof files, with sizes, SHA-256,
node/record counts, solved-marker counts, transposition/loop markers, and
status. `inventory.py` regenerates it.

### 1.1 Source and verifier

| Artifact | SHA-256 | Role |
|---|---|---|
| `watkins/INSTRUCTIONS` | `0accc362334173494095993edb5a707f4b4734285e397e7c94cdd55ba62860cd` | Rules, workflow, known bugs |
| `LOSINGv1/LCsolved.tex` | `a6f1ae1b75afa8c09a47ebcd96304525aff24a8dd8b326100bf9bae0ad9631ec` | Game definition, history, TB corrections |
| `LOSINGv1/verify_win.c` | `6c741af3fcd5790235384bbd4c16148c568992809f845551608ddfdedd2673f5` | Win-tree verifier |
| `LOSINGv1/proof_invert.c` | `5ceaafe6b5ef6fcbd32c8871fdcf56e2f8d865d9ac3dfaaba66436ef90d78a46` | Rank-mirror + NULL inversion |
| `LOSINGv1/dump_wintree.c` | `40d65dfd1097bbf8c74bc1df8564e8b709b334b25f849d3b69f30587eb732e57` | Win-tree dumper |
| `LOSINGv1/dump_book.c` | `f5fdeb86ad34d9bd64fab2ba4f71dd6254556faa52029603cc3bcc284cf3490e` | Book dumper |
| `LOSINGv1/losing.h` | `f4d8211f59b2b5399d980b0dcdde88891b794dabdc9c7231410cd381b66f493f` | Move/piece definitions |
| `CombinedJan05.tar` | `470c39f9d5c8ad5bbdccf3f07fb4eef37dfd8ed6b521405d5c23ea37d5a256c7` | Archive wrapper, not a revision |

No canonical version string exists in the files. Provenance is
`revision_status=UNVERSIONED`, `archive=CombinedJan05`, plus the source and
verifier SHA-256 values.

### 1.2 Proof files

| File | Size (bytes) | Parsed nodes | Status |
|---|---:|---:|---|
| `e3c6.done` | 13,008,906 | 2,168,147 | `VERIFIED` |
| `easy12.done` | 8,416,906 | 1,402,815 | `FAILED` |
| `TEMP.proof` | 7,208 | 1,198 | `FAILED` |
| `e3b5.done` | 515,672,534 | 85,944,995 | `UNVERIFIED` |
| `e3e6.done` | 281,686,962 | 46,946,885 | `UNVERIFIED` |
| `e3g5.done` | 281,448,108 | 46,907,820 | `UNVERIFIED` |
| `e3c5.done` | 1,371,017,242 | 228,501,053 | `UNVERIFIED` |
| `f3d5_new.proof` | 75,385,996 | 12,564,331 | `UNVERIFIED` |
| `e3Nc6.done` | 66,576,186 | 11,095,995 | `UNVERIFIED` |
| `c3e5.rev` | 46,736,584 | 7,789,429 | `UNVERIFIED` |

`e3c6.done` hashes `f989cdf020da9ca98084af24ceb74fc12cc8111c528125607f9cb7906dc58eeb`.
Its local verifier output is:

```text
Tree size 2168148
tb4 0 trans 32234 terminal 155056 internal 1980858 forced 1034043
MAXREV 40 maxdp 137
OK
```

An independent rerun against the WSL binaries remains pending. `easy12.done`
fails with eight missing Black moves. `TEMP.proof` fails; the
source documentation itself says it is a search proof that will not pass
verification and does not indicate Black draw(+) versus White win. Both are
`FAILED`, not `DRAW`, not `UNKNOWN`, and not admissible.

`UNVERIFIED` is not correctness evidence. The seven unverified trees total
439,750,508 parsed nodes; none is currently certified.

### 1.3 Books: `g3` and all 82 containers

`inventory.json` contains 82 `.book` files under
`/home/youpiter/work/watkins/LOSINGv1/BOOKS`, including `split/`,
`split_full/`, and `g3_a5.book`. The aggregate is not deduplicated by
position; `split` and `split_full` are separate containers.

| Metric | Value |
|---|---:|
| Book files | 82 |
| Bytes | 1,934,817,104 |
| Position nodes | 43,973,034 |
| `won` markers | 18,952,728 |
| `lost` markers | 161,476 |
| `unproven` markers | 24,858,830 |
| `draw` markers at positions | 0 |

`g3_a5.book`:

| Metric | Value |
|---|---:|
| SHA-256 | `8bd467bc87853b1c8acd7478a2884b2df96740936af0968b181db6981395195f` |
| Size | 772,952,004 bytes |
| Position nodes | 17,567,090 |
| `won` | 7,490,136 |
| `lost` | 75,866 |
| `unproven` | 10,001,088 |
| Transposition pointers | 472,169 |
| Loop markers | 617,454 |
| Child pointers | 1,314,700 |
| Sibling pointers | 16,236,364 |

A `.book` marker is **side-to-move success/failure** under the White-must-win
regime, not a fixed White WDL:

- `won`: side to move can force its objective. If side is White, that is a
  White win. If side is Black, it may be a Black draw or Black win.
- `lost`: side to move cannot force its objective. If side is Black, White
  wins. If side is White, White cannot win; this may be a draw or a Black win,
  not necessarily a Black win.
- `draw` (both fields zero): draw under joint rules, a Black success under
  White-must-win; not automatically a Lichess draw.
- `unproven`: no exact label.

Therefore `validate_book.py`'s `won=+1/lost=-1` mapping is not a Lichess
three-class WDL conversion. The 634 `g3_a5` derived rows are candidate
material, not certified labels. The 7,566,002 solved claims in `g3_a5` are
side-to-move claims; 0 are certified and 0 are training-eligible.

### 1.4 Derived corpus, `KNOWN`, LCTB

`book_positions.jsonl`:

- 3,363 rows, SHA-256 `b83d1366560fe71c45ba4fc027520b6dcbbf2070648905b3e3532c5b3909f7c2`.
- 1,296 rows from flagged sources: 337 `easy12.done` (failed), 325 missing
  `e3b6.proof`, 634 out-of-directory `g3_a5.book`.
- 2,067 rows remain after those exclusions, but they are not automatically
  valid; they lack certified provenance and correct promotion decoding.
- 2 rows contain promotion moves decoded with the wrong promotion letters.
- No manifest; no row-level source hash, ruleset, perspective, history, clock,
  verifier status, or dependency closure.

`KNOWN`:

- 4,096 payload shards (`KNOWN0x*`) plus 4,096 index files (`iKNOWN0x*`).
- 126,862,538 bytes across 8,192 files (149 MiB filesystem usage); payload alone is 125,312,250 bytes.
- Hash-indexed store, not a proof format. Requires `knownutil verify` or
  repair; no exact label until verified.

`LCTB`:

- 2- and 3-piece only: 75 compressed files and 288 flat files, 363 total,
  about 3.4 MB.
- No 4- or 5-piece tablebase is present.
- `e3c6` verification used `tb4 0` and `CHECK_TBS` off, so that particular
  proof does not depend on the missing 4/5-piece files.
- Other proofs may depend on them; do not assume they do not.

## 2. Rules, perspective, and WDL class

Game rules from `LCsolved.tex`:

- Compulsory capture; choice among multiple captures.
- King is not royal; no castling.
- Promotion to king is allowed.
- Proofs use joint FICS/International rules and assume White must win; Black
  needs only a draw.
- No draws are proven. A draw is a Black success under this regime.

WDL class index used by the model:

```text
index 0 = win
index 1 = draw
index 2 = loss
```

A White-win proof yields only class 0 or class 2 from side-to-move:

```text
WDL_STM = +1 when side_to_move is White   -> class 0
WDL_STM = -1 when side_to_move is Black   -> class 2
draw label = never emitted by these proofs
```

Do not use a standard-chess centipawn-to-WDL mapping. Do not map a `lost`
book marker automatically to class 2. Only a decisive proof of the actual
result admits class 2.

## 3. Inversion and repetition

`proof_invert.c` mirrors ranks with `mv ^= 07070` and adds/removes a NULL at
the prolog head. NULL toggles side to move. This is a board/rank symmetry
transform, not logical negation. Record:

```text
inversion = none | rank_mirror_null
inverted_from_sha256
inversion_verified_by
```

Without a fresh verifier run, reject an inverted artifact as exact.

Repetition identity is **not full FEN**:

```text
position_key = FEN fields 1-4 (board, side, castling, en passant)
```

Counters are separate. Seed the initial position before replay. Any repeated
`position_key` in the exact path is `UNSUPPORTED_HISTORY` for exact labels.
The fixture test uses a real reversible cycle
`g1f3 g8f6 f3g1 f6g8` twice and detects repeats at plies 4-8; the full FEN
differs because the counters advance.

## 4. History context schema

Every row must carry:

```text
ruleset_id          watkins_joint_fics_international_v1
fen                 board state
board_key           FEN fields 1-4
history_scope       proof_path | game_path | unknown
history_digest      sha256 of the exact prolog/game move sequence
proof_path_id       source_sha256:node_index (proof_path only)
game_id             required for game_path
halfmove_clock      non-negative integer
repetition_key      board_key
```

Missing or malformed context is `INSUFFICIENT_CONTEXT` and cannot be compared
or admitted. A string such as `"proof_path"` is only a category; it is not an
identity. Different prolog hashes are different histories even if the board
and clock match.

## 5. Fixture

File: `/home/youpiter/work/betachess/BetaChess-main/tools/oracle_audit/fixture/e3c6_white_win_2ply.proof`

- 86 bytes; SHA-256 `5db894f9fef523104267efe74000a46799f3ed074625c929ac466ed42832f266`.
- Source `e3c6.done` SHA-256 `f989cdf...`; source nodes 1..29 path, node 30
  root, node 31 reply.
- Prolog count 34; two nodes: `h3f4`, `h4f4`.
- History digest `1b17db3674297d2797b310f3cac840e70f53ef5ba085a3287019d424e04f0aaa`.
- Root FEN `1nb1kbnr/1p1p1p1p/3p3p/8/7q/6nN/8/8 w - - 0 18`.
- Root legal: `h3f2 h3f4 h3g1 h3g5`; certified `h3f4`.
- Black reply FEN `.../5N1q/6n1/... b - - 1 18`; only legal `h4f4`;
  `WDL_STM=-1`.
- Terminal FEN `.../5q2/6n1/... w - - 0 19`; no White pieces, no legal moves;
  `WDL_STM=+1`.
- Original C verifier: `Tree size is 3 ... MAXREV 1 maxdp 37 ... OK`.
- Protocol: `VERIFIED`; `policy_weight=0`; `moves_left_weight=0`;
  `q_weight=0`; `history_scope=proof_path`; `clock=proof-path reconstructed`;
  `inversion=none`.

Tests in `verify_fixture.py`:

- SHA/header/prolog/node count.
- All promotion codes 2..6 (N/B/R/Q/K), plus an actual `a7a8` promotion replay.
- Root FEN, legal moves, `+1`.
- Black reply set, legal move, `-1`.
- Terminal no pieces/no moves, `+1`.
- Sign inversion.
- Unsupported history/digest/clock rejection.
- Real reversible-cycle detection.
- Unknown transposition rejection and verified-target acceptance.
- External C verifier prints `OK`.

Run:

```bash
cd /home/youpiter/work/betachess/BetaChess-main/tools/oracle_audit
/home/youpiter/work/venv/bin/python verify_fixture.py
```

Current result: all checks pass. This is fixture evidence, not full-corpus
validation.

## 6. Oracle value-only contract

Source code `oracle_value=9`, distinct from `human=6` and `lichess_bot=8`.

Required row fields:

```json
{
  "source": "oracle_value",
  "state": "<8x8x16>",
  "wdl_stm": 1,
  "wdl_class_index": 0,
  "policy_weight": 0.0,
  "moves_left_weight": 0.0,
  "q_weight": 0.0,
  "ruleset_id": "watkins_joint_fics_international_v1",
  "winner": "white",
  "perspective": "side_to_move",
  "proof_status": "VERIFIED",
  "proof_file": "e3c6.done",
  "proof_sha256": "f989cdf...",
  "verifier_sha256": "6c741af3...",
  "proof_node": 30,
  "prolog_hash": "1b17db36...",
  "history_digest": "1b17db36...",
  "history_scope": "proof_path",
  "proof_path_id": "f989cdf...:30",
  "halfmove_clock": 0,
  "repetition_key": "board_fields_1_4",
  "inversion": "none"
}
```

Rules:

- Policy, moves-left, and Q weights are exactly zero, per row and in the
  source default. Do not rely on one layer.
- No policy, moves-left, or Q target.
- `wdl_stm=+1` maps to class 0; `-1` maps to class 2. No draw is emitted.
- `lost`/disproof book markers are not class 2 unless a decisive proof says so.
- `DERIVED`, `NOT_PROOF`, `FAILED`, `UNVERIFIED`, unknown, unsolved, and
  unresolved-trans nodes are rejected.
- History/digest/clock must match exactly; otherwise `INSUFFICIENT_CONTEXT`.

## 7. Quota modes

Do not combine incompatible constraints. Two modes:

### 7.1 Single-family smoke mode

```text
mode = single_family_smoke
families = {e3c6}
max_oracle_rows_per_batch = 25
batch_size = 256
max_row_share = 0.09765625
family_diversity_cap = EXEMPT (documented)
representative = false
```

This is a smoke test. It is not representative oracle training and cannot be
used to claim family generality.

### 7.2 Multi-family mode

```text
mode = multi_family
max_oracle_row_share = 0.10
max_rows_per_family_per_batch = 8   (configurable)
rolling_window_batches = 1024
max_family_share_window = 0.20
min_families = 5
preflight: families * max_rows_per_family >= oracle_slots
```

At batch 256, 10% is 25.6, so 25 rows is the maximum and 9.765625%, not
exactly 10%. With 8 rows/family, 4 families can fill 25; the 20% window cap
requires at least 5 families. If fewer than 5 verified families exist, the
multi-family mode fails preflight; use smoke mode only.

No one-row-per-family rule. Diversity is a rolling-window constraint, not a
per-batch equality.

Value coefficient: start the smoke test at `lambda_o=0.10` against human
`lambda_h` in `{0.02, 0.035, 0.05}`. The candidate sweep is
`lambda_o in {0.05, 0.10, 0.20}`. The row share never sets the loss
coefficient.

A row quota does not control value influence. The contract requires an explicit
oracle value coefficient `lambda_o` and logging of:

- realized oracle row share;
- `lambda_o`, weighted oracle value loss, and weighted human value loss;
- sampled shared-trunk gradient contribution by policy and value;
- per-family exposure over the rolling window.

## 8. Split and overlap policy

Do not use a global connected-component assignment. It can collapse all
opening families through shared prefixes or endgames.

Three distinct evaluations:

1. **Unseen-family:** hold out complete source families by `proof_sha256`.
   Report cross-family board overlap; do not merge all families.
2. **Unseen-state:** remove every training row whose `board_key` appears in
   evaluation. Report removed rows and percentage.
3. **In-family interpolation:** measured separately and labeled; never used as
   a generalization claim.

Measure component sizes with `component_size_report` before choosing any
component strategy. A giant component is a warning, not a split instruction.

Check three identities:

- raw board key (FEN fields 1-4);
- actual model input hash;
- enabled-symmetry canonical hash.

If `input_hash` or `symmetry_hash` is absent, report `NOT_CHECKED`; do not
claim zero overlap.

Human/oracle conflict:

- Same exact context key, different `wdl_stm`:
  `HUMAN_ORACLE_VALUE_CONFLICT`; quarantine both rows for review.
- Same board, different history/digest/clock/ruleset: `UNCOMPARABLE`, not a
  conflict.
- Missing context: `INSUFFICIENT_CONTEXT`, not a comparison.

`conflict_overlap.py` now tests: same exact context agreement, opposite-WDL
conflict, different prolog digest, missing history, ruleset mismatch, raw-board
versus input overlap, and giant-component measurement. It does not scan a real
dataset; real scans are `NOT RUN`.

`book_semantics.py` tests the disproof trap: `lost` with White to move is
`WHITE_CANNOT_WIN`, not a decisive loss; `won` with Black to move is
`BLACK_SUCCESS_OR_DRAW`, not necessarily a Black win.

## 9. `g3` books: salvage path

`g3` content is not discarded because it is outside `datasets/opening_book` or
because it is `.book`. It is also not admitted from a bare solved flag.

Per candidate node:

1. Decode `good`/`bad` with the original C semantics and determine the side to
   move from a verified parent chain.
2. Classify as `WHITE_WIN`, `WHITE_CANNOT_WIN`, `BLACK_SUCCESS`,
   `UNPROVEN`, or `UNRESOLVED`; do not equate `WHITE_CANNOT_WIN` with
   `BLACK_WIN`.
3. Resolve the dependency closure: child/sibling moves, transposition target,
   terminal result, and any tablebase claim. Missing dependencies mean
   `UNRESOLVED`.
4. Export a certificate or verify the closure with an independent checker.
5. Admit only the certified subtree; leave the rest unresolved.

`g3_a5` has 7,490,136 `won` markers, 75,866 `lost`, and 10,001,088
`unproven`. Its 634 derived corpus rows are not certified. The 7.57M
`won+lost` are side-to-move claims, not 7.57M White wins.

## 10. Coverage waterfall

Counts are artifact/row counts, not "all games." The human dataset is not
ingested.

| Artifact/group | File records | Parsed nodes/rows | Candidate solved | Certified proof/root | Compatible contexts | Dedup states | Split family | Training eligible | Sampled |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `e3c6.done` | 2,168,148 | 2,168,147 | n/a | 1 full tree | 3 fixture states | 3 | `e3c6` | 0 | 0 |
| 7 unverified proofs | 439,750,515 | 439,750,508 | 0 | 0 | 0 | 0 | hold | 0 | 0 |
| `easy12.done` | 1,402,816 | 1,402,815 | 0 | 0 | 0 | 0 | reject | 0 | 0 |
| `TEMP.proof` | 1,199 | 1,198 | 0 | 0 | 0 | 0 | reject | 0 | 0 |
| `g3_a5.book` | 17,567,091 | 17,567,090 | 7,566,002 | 0 | 0 | 0 | `g3_a5` | 0 | 634 derived |
| All 82 books | 82 files | 43,973,034 | 19,114,204 | 0 | 0 | 0 | 82 containers | 0 | 634 derived |
| `book_positions` | 3,363 | 3,363 | 0 | 0 | 0 | 2,067 after exclusions | none | 0 | 0 |
| `KNOWN` | 8,192 files | 0 parsed | 0 | 0 | 0 | 0 | none | 0 | 0 |
| `LCTB` | 363 files | 0 parsed | 0 | 0 | 0 | 0 | none | 0 | 0 |
| Human games | 0 | 0 | 0 | 0 | 0 | 0 | none | 0 | 0 |

“All 82 books” counts are container-level and not position-deduplicated;
`split` and `split_full` contain overlapping material. “Candidate solved”
counts `won+lost` book markers, which are not all White wins.

Depth, material, and side-to-move distributions for the 43.97M book nodes are
`NOT COLLECTED`; they require parent-chain replay and side assignment. They
are next-verification work, not a claim of complete corpus coverage. The
`inventory.json` class counts are label counts, not certified WDL.

## 11. Review gates

### P0: block ingestion/training

1. Fix promotion mapping to `2=n, 3=b, 4=r, 5=q, 6=k`; add all-code and
   actual-replay tests.
2. Rebuild derived data only after verified sources; current
   `book_positions.jsonl` is not admissible.
3. Use the validated context schema; missing digest/clock is
   `INSUFFICIENT_CONTEXT`.
4. Fix repetition to use `position_key` and seed the initial state; actual
   reversible-cycle test must pass.
5. Replace incompatible quotas with smoke/multi-family modes and explicit
   feasibility.
6. Do not use global components as the default split; report unseen-family
   and unseen-state separately; check input/symmetry overlap.
7. Inventory all 82 books and preserve `g3`; require certificate/dependency
   closure for solved flags.
8. Keep oracle policy/moves-left/Q weights zero and do not train until review.

### P1: bounded verification proposal

1. Verify only the fixture and `e3c6` for now; no full proof ingestion.
2. Build a certificate prototype for a small `g3_a5` subtree: parent chain,
   side to move, child/sibling closure, terminal checks, and an independent
   checker.
3. Verify one held-out family (`e3b5` or `e3e6`) before calling it a holdout.
4. Produce a real per-artifact waterfall with exclusion reasons and
   label/depth/material distributions.
5. Run conflict/overlap on real manifests; report
   `INSUFFICIENT_CONTEXT`, conflicts, removed states, and input/symmetry
   overlap.

### P2: before any promotion

6. Full source verification of proposed families.
7. Rule-compatibility tests for every terminal convention and WDL class index.
8. A manifest per artifact with checksum, verifier stdout, rules, perspective,
   inversion, corrections, and dependency closure.

## 12. Non-actions

- No full proof tree was ingested into a dataset.
- No oracle shard, manifest, or training row was created.
- No human-game dataset was ingested.
- No training or self-play was launched.
- No production pointer, checkpoint, or dataset was changed.
- No repository source was edited.
- No broad download was performed.

Files:

```text
AUDIT.md
inventory.json
inventory.py
verify_fixture.py
conflict_overlap.py
book_semantics.py
fixture/e3c6_white_win_2ply.proof
fixture/e3c6_white_win_2ply.json
```
