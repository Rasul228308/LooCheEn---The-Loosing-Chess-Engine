"""Segmented-run supervision: resume from the last verified boundary.

The full5-lite trainer runs one ``train()`` call per segment; each segment
writes an atomic boundary (model + resume sidecar + manifest) before the next
starts. This module owns only the retry/PAUSE policy so it can be tested
without a GPU: a segment is (re)run until it reports success, a PAUSE file is
honoured between segments, and failures are retried at most ``max_resumes``
times for the whole run (a failure inside a segment always restarts that
segment from its last verified boundary).

Numerical provenance: ``docs/NUMERICAL_DECISIONS.md`` (full5-lite section).
"""
from __future__ import annotations

from pathlib import Path

FATAL_EXIT_CODES = frozenset({6, 7, 10})


def supervise_segments(
    segments,
    *,
    run_segment,
    is_complete,
    pause_path=None,
    max_resumes: int = 2,
    log=print,
) -> tuple[str, int]:
    """Run segments in order; returns ``(status, resumes_used)``.

    ``run_segment(k)`` returns a process exit code; ``is_complete(k)`` must be
    true only for a verified boundary. A non-zero, non-fatal exit is retried
    (auto-resume) up to ``max_resumes`` times in total. Fatal codes stop the
    run immediately. Status is ``COMPLETE``, ``PAUSED`` or ``FAILED``.
    """
    resumes = 0
    for k in segments:
        if pause_path is not None and Path(pause_path).exists():
            log(f"[supervisor] PAUSE file present before segment {k}; stopping")
            return "PAUSED", resumes
        while not is_complete(k):
            rc = int(run_segment(k))
            if rc == 0:
                if not is_complete(k):
                    log(f"[supervisor] segment {k} exited 0 without a boundary")
                    return "FAILED", resumes
                break
            if rc in FATAL_EXIT_CODES:
                log(f"[supervisor] segment {k} fatal exit {rc}; not retrying")
                return "FAILED", resumes
            resumes += 1
            if resumes > int(max_resumes):
                log(
                    f"[supervisor] segment {k} failed (exit {rc}); "
                    f"resume budget {max_resumes} exhausted"
                )
                return "FAILED", resumes
            log(
                f"[supervisor] segment {k} failed (exit {rc}); "
                f"resuming from its last verified boundary "
                f"({resumes}/{max_resumes})"
            )
        log(f"[supervisor] segment {k} complete")
    if pause_path is not None and Path(pause_path).exists():
        log("[supervisor] PAUSE file present after final segment; stopping")
        return "PAUSED", resumes
    return "COMPLETE", resumes
