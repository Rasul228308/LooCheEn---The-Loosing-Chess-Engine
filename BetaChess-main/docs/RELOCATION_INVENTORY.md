# Preflight Relocation / Cleanup Inventory

Date: 2026-11-02

Canonical Git root: `/home/youpiter/work/betachess`
Canonical application root: `/home/youpiter/work/betachess/BetaChess-main`

No nested Git repositories were found in the external scratch directories.
The external directories are ordinary scratch trees, not separate projects.

## Consolidated into the main project

| External source | Main destination | Contents / verification |
|---|---|---|
| `work/antichess_supervised_preflight` | `tools/human_preflight/` | scripts, READINESS, manifests, out reports; 328K |
| `work/antichess_watkins_audit` | `tools/oracle_audit/` | audit, fixtures, inventory, verifier scripts; 236K |
| `work/human_antichess_acquisition_20261101` | `datasets/human_antichess_preflight/` | raw PGNs, prepared v1/v2, pool v3/v4, manifests; 433M |
| `work/antichess_watkins_audit/fixture` | `datasets/oracle_fixtures/fixture/` | 86-byte proof + metadata; 20K |
| `work/antichess_watkins_audit/AUDIT.md` | `docs/ORACLE_WATKINS_AUDIT.md` | updated paths |

Data preservation checks: `reports/copy_hash_verification.json` compares every
copied data/manifest file under `raw/`, `prepared/`, `manifests/`, `pool*/`,
and `reports/`. Result: 104/104 files identical, 453,169,852 bytes, zero
missing, zero hash mismatches. Six new files exist only in the main tree:
the held-out-account manifest and five v2/encoding reports. Scripts/docs were
copied and their internal absolute paths were updated; scripts are not claimed
byte-identical because paths changed.

## External paths pending deletion approval

Do not delete yet. Remove only after review confirms no other owner uses them.

```text
/home/youpiter/work/antichess_supervised_preflight        193,759 bytes / 41 files
/home/youpiter/work/antichess_watkins_audit               198,597 bytes / 13 files
/home/youpiter/work/human_antichess_acquisition_20261101  453,268,197 bytes / 123 files
```

Zero-byte shell artifacts, also pending approval, not project inputs:

```text
/home/youpiter/work/Internally (eg TBs) a stalemate with differing results under FICS and International rules is denoted a draw (and thus a Black win under the White-must-win regime).
/home/youpiter/work/This means that a stalemate with White-to-move wins for when Black has more pieces (Black-to-move always 'wins' via stalemate, as a draw suffices).
/home/youpiter/work/=
```

`datasets/` and `model_data/` are ignored by `BetaChess-main/.gitignore:14-15`.
`git check-ignore` confirms `datasets/human_antichess_preflight`,
`datasets/oracle_fixtures`, `datasets/opening_book`, and the iter235 checkpoint
are ignored.

## Repository state / ownership

Concurrent diagnostics work is not part of this commit set and was left
untouched:

```text
M  BetaChess-main/config.py
M  BetaChess-main/tools/README.md
?? BetaChess-main/tools/diagnostics_orchestrator.py
?? BetaChess-main/docs/diagnostics_orchestrator_gaps.md
?? BetaChess-main/tests/test_diagnostics_orchestrator_measurement.py
?? BetaChess-main/tests/test_diagnostics_orchestrator_reporter.py
?? git_history.txt
```

Task-owned changes are committed in five groups:

```text
fix(encoding): encoding.py, native_core/src/movegen.rs,
  tests/test_core.py, tests/test_native.py, docs/KING_PROMOTION_DIFF.patch
fix(watkins): tools/watkins_book.py, tests/test_watkins_book.py
feat(human-preflight): tools/human_preflight/ (including monthly/)
docs(oracle): tools/oracle_audit/, docs/ORACLE_WATKINS_AUDIT.md
docs(monthly): README.md, docs/LICHESS_MONTHLY_*.md,
  docs/NUMERICAL_DECISIONS.md, docs/RELOCATION_INVENTORY.md, docs/reports/
```

Bulk data under `datasets/human_antichess_preflight/` and
`datasets/oracle_fixtures/` is generated and outside Git.

## Remaining approval items

1. Confirm deletion of the three external scratch directories.
2. Confirm the king-promotion remap on planes 56-58 with the owner of the
   encoding/search interface. It preserves 4672 actions and checkpoint shape
   but changes what those pawn planes mean.
3. Confirm (or replace) the proposed 3e-4 adaptation LR before smoke.
4. Confirm the external-directory deletion and whether the zero-byte shell
   artifacts should be removed.
