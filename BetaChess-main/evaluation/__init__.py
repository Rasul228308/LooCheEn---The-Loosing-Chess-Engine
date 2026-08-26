"""Evaluation package — candidate-vs-baseline gate (arena) and arena
benchmarks. Re-exports the arena public API so ``from evaluation import ...``
keeps working."""
from evaluation.arena import (  # noqa: F401
    append_promotion_log,
    evaluate_candidate,
    evaluate_candidate_checkpoints,
    evaluate_candidate_sprt,
    evaluate_candidate_sprt_checkpoints,
    game_to_pgn,
    load_net_from_checkpoint,
    play_eval_game,
    promotion_passed,
    score_for_candidate,
)
