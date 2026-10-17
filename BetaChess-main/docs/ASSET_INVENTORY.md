# Asset inventory (Git vs F)
Git (origin/main): code, tests, configs, build defs, frozen eval defs, storage paths, instructions.
F (ASSET_ROOT): selected checkpoints (iter235, iter236), trained8 fixtures (backup+active), frozen search_quality_suite.json, curated research (diagnostics/curated), original backup (mirror/bundle/workdir-required), manifests.
Recovery distinctions: run again vs resume exactly vs recompute historical result.
Checkpoints: iter235 b20d78c14799cdb31a1bf33831d4823603985d7f9ef64abae65d8c4738a49d88 (resume-selected), iter236 ed1a4c6447b76338ba2dbb8aee18796858bcdc6b3e0e4a60d00f95d16ba4398b (arena-tested). Both protected.
Storage config: `BetaChess-main/storage_paths.py` (top level). Asset paths are relative to ASSET_ROOT.
F: read-only spot check verified these hashes and 120-position suite load on 2026-10-17.
What is NOT verified: recovery from current origin/main (local-revision rehearsal only; no push authorized); full engine rewiring (only checkpoint/eval-suite/holdout consumers are wired); run/scratch/research roots resolved but not yet consumed by run writers.
Default long-term storage: **F:** is the default location for bulky, session-spanning material (selected checkpoints, datasets/corpora, proof corpora, finalized research records, historical reports/plots). C: holds the lean working checkout plus bounded scratch. New agents write long-lived assets under ASSET_ROOT / RESEARCH_ROOT (F:).
