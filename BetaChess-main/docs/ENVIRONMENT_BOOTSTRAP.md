# Environment bootstrap (durable)

Reproduce a working lint/test environment without the temporary shims used
during recovery. Run everything from the git root (the outer folder), where
tracked source lives under `BetaChess-main/`.

## 1. Create the virtualenv at the expected path

The generated `.git/hooks/pre-commit` hard-codes the interpreter
`C:\Users\Rassul J\Desktop\BetaChess-main\.venv\Scripts\python.exe` (git root
`.venv`). Create it there:

```pwsh
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r BetaChess-main\requirements.txt
.\.venv\Scripts\python.exe -m pip install -e "BetaChess-main[dev]"
```

`requirements.txt` omits `tensorboard`; the `[dev]` extras add `ruff`,
`pytest`, and `pre-commit`.

## 2. Reinstall the git hooks

```pwsh
.\.venv\Scripts\python.exe -m pre_commit install
```

This rewrites `.git/hooks/pre-commit` with the interpreter now present. Verify:

```pwsh
.\.venv\Scripts\python.exe -m pre_commit run --all-files
```

## 3. Fallback when hook environments cannot build offline

If `pre-commit` cannot fetch pinned hook revisions, run the pinned standard
directly (the hook is ruff-only, rev `v0.15.21`, line-length 120):

```pwsh
.\.venv\Scripts\python.exe -m ruff check BetaChess-main
.\.venv\Scripts\python.exe -m ruff format --check BetaChess-main
```

Do not commit with `git commit --no-verify`; use the fallback above instead.

## Current recovery state (2026-10-18)

- `.venv` is **absent**, so `.git/hooks/pre-commit` currently fails with
  "`pre-commit` not found" and `git commit` is blocked until step 1+2 run.
- Workaround used during recovery: a process-local `pre-commit` shim on `PATH`
  (`#!/bin/sh` / `exec python -m pre_commit "$@"`), removed after each commit.
  This is a stopgap, not the durable fix; prefer steps 1–2.

## Storage environment (F: as default long-term location)

F: is the default long-term location for bulky, session-spanning material
(selected checkpoints, datasets/corpora, proof corpora, finalized research
records, historical reports/plots). C: holds the lean checkout plus bounded
scratch. Set these to activate explicit storage resolution (all optional;
without `ASSET_ROOT` every consumer keeps its cwd-relative behavior):

```pwsh
$env:ASSET_ROOT    = "F:\BetaChess-assets"   # checkpoints, suite, datasets
$env:RUN_ROOT      = "<project>\runs"
$env:SCRATCH_ROOT  = "<project>\scratch"
$env:RESEARCH_ROOT = "F:\BetaChess-assets\research"
```

Recovery inputs verified read-only at `F:\backup\workdir-required\BetaChess-main`
(iter235, iter236, `search_quality_suite.json`); see `ASSET_INVENTORY.md`.
