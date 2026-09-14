# Diagnostic profile + measured bottleneck report

## Fast diagnostic profiles (instrumentation fixtures; NOT strength runs)

`tools/run_sample40_continuation.py prepare --profile <name>` presets:

| profile | depths | games | max_positions | gradient audit | purpose |
|---|---:|---:|---:|---|---|
| `diagnostic_2iter` | 2 | 64 | 20,000 | auto-on | verify ledger/audit/probe/manifests; catch wiring bugs |
| `diagnostic_5iter` | 5 | 128 | 40,000 | auto-on | stable overhead + delayed instrumentation/data bugs |

The sampling ledger (P3C) is always-on for all runs. Activation capture is the
read-only frozen probe (`tools/activation_probe.py`), not a settings change.

## diagnostic_2iter measured run (2026-09-14)

- wall ~142 s/iteration; self-play 26.7 s, train 57.6 s, search-quality benchmark 57.6 s.
- 64 games; NN ~330 evals/s, ~190 positions/s; audit 192 attempts (1 non-finite,
  skipped); ledger 64 games/iteration observed.
- At this small scale, **training and the search-quality benchmark dominate**;
  self-play is minor.

## Full-recipe stage balance (monitor60, 1000 games / reads 300, n=60)

| stage | mean s/iter | max s/iter |
|---|---:|---:|
| self-play (MCTS + NN inference) | **308.8** | 316.9 |
| train | 149.8 | 468.6 |
| shadow SPRT | 67.6 | 385.5 |
| search-quality benchmark | 54.6 | 60.6 |

Wall ~580 s ≈ 9.7 min/iteration.

## Largest measured bottleneck (do not refactor blindly)

**Self-play MCTS + NN inference (~309 s/iter, ~53% of wall)** is the dominant
bottleneck at the real recipe; training is second (~150 s). The prior A/B already
showed the run is inference-starved (GPU ~13% util, MCTS not CPU-bound), so the
bounded next step is to profile the native MCTS read-rate/batching path and test
a *single* inference-efficiency change in isolation — **not** a broad
speed refactor, and **not** as part of the matched control (which must keep the
recipe frozen).

No training/data-path change was made in this pass. Optimizing the bottleneck is
deferred to a dedicated, isolated change after the matched control.
