# Removed old pre-pretraining reports

First human-pretraining work commit: 11aefe5 (2026-11-20,
`feat(human-preflight): add preflight and monthly-p1 tooling`); first
human-only training path: 12ec1d5 (2026-11-21).

Selection: tracked files named `*REPORT*.md`, `docs/*.md`, or
`*report*.json/md`, last commit strictly before 2026-11-20, excluding
AGENTS/AGENT_STATE/NUMERICAL_DECISIONS/README, do-not-touch files, files
referenced by AGENTS.md/AGENT_STATE.md/config, V4W work, and files with
uncommitted changes.

All 19 files below were proven before removal with
`git ls-files --error-unmatch`, `git diff --quiet HEAD -- <p>`,
`git cat-file -e HEAD:<p>`, and `git log --oneline -1 -- <p>`.

| path | last commit | date | bytes |
|---|---|---|---|
| BetaChess-main/REPORTS/REPORT.md | 2a48743 | 2026-10-31 | 17303 |
| BetaChess-main/REPORTS/selfplay_throughput/REPORT.md | fb4f176 | 2026-10-31 | 9826 |
| BetaChess-main/REPORTS/tt_clock_fix/REPORT.md | 4a6c8aa | 2026-10-31 | 20488 |
| BetaChess-main/docs/ASSET_INVENTORY.md | c635047 | 2026-10-18 | 1439 |
| BetaChess-main/docs/CLEANUP_GATE_B.md | 1f719e0 | 2026-10-17 | 1364 |
| BetaChess-main/docs/CURRENT_STATE.md | e173c19 | 2026-10-08 | 3200 |
| BetaChess-main/docs/DATASET_REGISTRY_AND_FOLDER_MAP.md | ee35fc5 | 2026-10-18 | 13784 |
| BetaChess-main/docs/ENVIRONMENT_BOOTSTRAP.md | c635047 | 2026-10-18 | 2662 |
| BetaChess-main/docs/EXPERIMENT_INDEX.md | ab05615 | 2026-10-08 | 2866 |
| BetaChess-main/docs/GATE_C_VERIFICATION_PLAN.md | 6455f99 | 2026-10-17 | 1436 |
| BetaChess-main/docs/RECOVERY_WORKSPACE_TASK_FINAL.md | c2e1bc8 | 2026-10-17 | 4417 |
| BetaChess-main/docs/REPOSITORY_MAP.md | e173c19 | 2026-10-08 | 4454 |
| BetaChess-main/docs/RETENTION_POLICY.md | e173c19 | 2026-10-08 | 3060 |
| BetaChess-main/docs/STORAGE_SYNC_SPEC.md | 0507ad4 | 2026-10-18 | 6909 |
| BetaChess-main/docs/agent/low_token_protocol.md | 98a3652 | 2026-09-24 | 3898 |
| BetaChess-main/docs/repository_cleanup_decisions.md | 977fdeb | 2026-09-20 | 2183 |
| BetaChess-main/docs/repository_retention_policy.md | 977fdeb | 2026-09-20 | 2934 |
| BetaChess-main/protocols/phase2_7/discrimination_report.json | 3470d9a | 2026-09-08 | 4134 |
| BetaChess-main/protocols/repository_concision_and_replay_horizon_report.md | a410e90 | 2026-09-20 | 6027 |

Restore any file with:

```
git show <last-commit>:<path> > <path>
```

Example:

```
git show e173c19:BetaChess-main/docs/CURRENT_STATE.md > BetaChess-main/docs/CURRENT_STATE.md
```
