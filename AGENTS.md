# BetaChess agent brief (stable prefix)

State: `BetaChess-main/docs/AGENT_STATE.md` (phase, decisions D1-D14, artifact register).
Repo map: `BetaChess-main/docs/REPO_MAP.md`.

## Paths

- Git root: `/home/youpiter/work/betachess`. Source: `BetaChess-main/`.
- Code: `BetaChess-main/beta_chess/`, `BetaChess-main/tools/`, `BetaChess-main/pipeline.py`.
- Tests: `BetaChess-main/tests/`. Ruff, line-length 120, from git root.
- Runtime data (`diagnostics/`, `runs/`, `logs/`, `datasets/`, `model_data/`) is gitignored.

## Hard rules (violating any = failure)

A1. No training, arena, SPRT, download, deletion, push, promotion, pointer change or
checkpoint-format change without explicit written approval in the current conversation.
A proposal is not an approval. Never run `wsl --shutdown`.
A2. Files stay inside this repo. No /tmp scripts, no external clones or worktrees. Never
`git stash`, `reset`, `checkout` or `clean` (concurrent work exists).
A3. Do not touch: `tools/diagnostics_orchestrator.py`, its tests,
`docs/diagnostics_orchestrator_gaps.md`, `config.py`, `tools/README.md`. Read-only; report
suspected needed edits instead.
A4. Small targeted edits, one file at a time, few new files. Delete scaffolding after
commit. Commit locally only; never push.
A5. Every number chosen by the agent goes into `docs/NUMERICAL_DECISIONS.md` with status
"proposed" and is referenced in the top comment of any script that uses it.
A6. Lichess speed = initial_seconds + 40*increment: <=29 ultrabullet, <=179 bullet,
<=479 blitz, <=1499 rapid, else classical.
A7. Human-only data. No bots, Watkins/oracle, book or API data in training. Oracle is
evaluation-only.
A8. Policy top-1/top-5 exclude forced rows (legal_count==1); top-k counts rows with
legal_count > k only. All-rows figures must be labelled "all rows".
A9. Goal: Lc0/AlphaZero-style static game pool, large run from iter235 later, no
validation loops. Only tripwires plus one small fixed probe.
A10. Never overwrite or move iter235 (sha256 b20d78c1...a49d88, 11,053,775 B), iter1/2/3
or production iter236. Never change the production pointer.

## Token protocol

B1. Never cat or read a whole file over ~80 lines; use `grep -n` and `sed -n 'A,Bp'`.
B2. Redirect long output to a log under `diagnostics/logs/`; read with `tail -n 40` or grep.
B3. Batch independent commands in one call. No polling loops, no sleep-and-check, no
re-reading a file already read this session.
B4. Chat reports: max 40 lines per phase, tables or key=value, each with a source
(path:line or log:line). No long outputs pasted.
B5. Do not re-read big docs; read only the lines needed.
B6. Read-only behavior for exploration; edit only when a step says so.
