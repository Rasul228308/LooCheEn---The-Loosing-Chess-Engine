"""Generation-aware replay capacity policy (pure, testable, no training side effects).

Replay in this repository is a *loader-side* row budget: ``load_some_previous_games``
walks back through ``datasets/iter{K}`` directories, selects a random subset per
generation under a geometric keep-ratio, and caps the concatenated result at
``training.max_replay_positions`` rows resident in RAM. On disk every generation
written so far is retained forever; the cap only bounds what the loader keeps for
one training iteration.

This module defines an explicit, generation-aware selection policy so a much
larger replay store can be retained with observed per-generation quotas, an
explicit global cap, and explicit age in iterations. It is a pure function of the
observed ``(generation, available_rows)`` inventory: no RNG global state, no file
access, no mutation of any replay store. The training path keeps the legacy
policy unless ``training.replay_generation_aware`` is enabled.
"""

from __future__ import annotations

from dataclasses import dataclass, field

AGE_BUCKETS = ("current", "1-2", "3-5", "6-10", "11+")


def age_bucket(age_iterations: int) -> str:
    """Bucket an insertion age in iterations: current, 1-2, 3-5, 6-10, 11+."""
    age = int(age_iterations)
    if age <= 0:
        return "current"
    if age <= 2:
        return "1-2"
    if age <= 5:
        return "3-5"
    if age <= 10:
        return "6-10"
    return "11+"


def current_keep_ratio(age_iterations: int) -> float:
    """The existing loader's geometric keep-ratio for a replay generation.

    Documents the pre-change behavior (``max(0, 1 - age*0.25)``): a generation
    older than 4 iterations contributes nothing even if the global cap is not
    reached. The generation-aware policy replaces this implicit horizon with an
    explicit per-generation quota plus an explicit global cap.
    """
    age = int(age_iterations)
    return max(0.0, 1.0 - age * 0.25)


@dataclass
class ReplayGeneration:
    """One observed replay generation (a ``datasets/iter{K}`` group)."""

    insertion_iteration: int
    available_rows: int
    source_class: str = "replay"
    source_type: str = "selfplay"


@dataclass
class GenerationSelection:
    insertion_iteration: int
    available_rows: int
    selected_rows: int
    age_iterations: int
    age_bucket: str
    source_class: str = "replay"


@dataclass
class SelectionResult:
    selected: list = field(default_factory=list)
    total_rows: int = 0
    generations_used: int = 0
    oldest_age_iterations: int | None = None
    global_cap: int = 0
    per_generation_cap: int = 0
    max_generations: int = 0
    cap_reached: bool = False

    def as_dict(self) -> dict:
        return {
            "total_rows": self.total_rows,
            "generations_used": self.generations_used,
            "oldest_age_iterations": self.oldest_age_iterations,
            "global_cap": self.global_cap,
            "per_generation_cap": self.per_generation_cap,
            "max_generations": self.max_generations,
            "cap_reached": self.cap_reached,
            "selected": [
                {
                    "insertion_iteration": s.insertion_iteration,
                    "available_rows": s.available_rows,
                    "selected_rows": s.selected_rows,
                    "age_iterations": s.age_iterations,
                    "age_bucket": s.age_bucket,
                    "source_class": s.source_class,
                }
                for s in self.selected
            ],
        }


def select_generation_aware(
    generations: list,
    current_iteration: int,
    global_cap: int,
    per_generation_cap: int = 0,
    max_generations: int = 0,
) -> SelectionResult:
    """Select replay rows newest-generation-first under explicit caps.

    - ``global_cap`` bounds total rows retained for the iteration (0 = unbounded).
    - ``per_generation_cap`` bounds rows taken from any one generation
      (0 = no per-generation quota).
    - ``max_generations`` bounds how many fresh generations participate
      (0 = no generation-count limit).
    - Each generation is taken in full up to its quota, newest first, until the
      global cap or generation-count limit is reached. Deterministic: no RNG.
    """
    ordered = sorted(generations, key=lambda g: int(g.insertion_iteration), reverse=True)
    result = SelectionResult(
        global_cap=int(global_cap),
        per_generation_cap=int(per_generation_cap),
        max_generations=int(max_generations),
    )
    used = 0
    for gen in ordered:
        if max_generations and used >= max_generations:
            break
        if global_cap and result.total_rows >= global_cap:
            result.cap_reached = True
            break
        if int(gen.available_rows) <= 0:
            continue
        quota = per_generation_cap if per_generation_cap > 0 else gen.available_rows
        take = min(int(gen.available_rows), int(quota))
        if global_cap:
            take = min(take, int(global_cap) - result.total_rows)
        if take <= 0:
            continue
        age = max(0, int(current_iteration) - int(gen.insertion_iteration))
        result.selected.append(
            GenerationSelection(
                insertion_iteration=int(gen.insertion_iteration),
                available_rows=int(gen.available_rows),
                selected_rows=take,
                age_iterations=age,
                age_bucket=age_bucket(age),
                source_class=gen.source_class,
            )
        )
        result.total_rows += take
        used += 1
        result.oldest_age_iterations = age
    if global_cap and result.total_rows >= global_cap:
        result.cap_reached = True
    result.generations_used = used
    return result


def generations_for_capacity(fresh_rows_per_iteration: int, global_cap: int, per_generation_cap: int = 0) -> float:
    """Approximate recent fresh generations retained under a global cap.

    Uses the observed per-iteration fresh row count (or the per-generation quota
    when set) so capacity can be expressed in generations rather than an
    arbitrary row count.
    """
    per_gen = int(per_generation_cap) if per_generation_cap > 0 else int(fresh_rows_per_iteration)
    if per_gen <= 0 or global_cap <= 0:
        return 0.0
    return round(global_cap / per_gen, 3)


def capacity_for_generations(fresh_rows_per_iteration: int, target_generations: float, hard_max: int) -> int:
    """Row cap needed to retain ``target_generations`` at the observed fresh size.

    Clamped to ``hard_max`` (a measured RAM-safe ceiling) so a generation target
    can never silently exceed the resource guardrail.
    """
    rows = int(round(int(fresh_rows_per_iteration) * float(target_generations)))
    if hard_max and hard_max > 0:
        rows = min(rows, int(hard_max))
    return max(0, rows)


def resolve_capacity(max_replay_positions: int, hard_max_positions: int = 0, allow_above_hard_max: bool = False) -> int:
    """Resolve the effective loader global cap under the safety ceiling.

    - Returns ``max_replay_positions`` clamped to ``hard_max_positions``.
    - Raises when the requested cap exceeds the ceiling and the explicit
      ``allow_above_hard_max`` override is not set (fail closed).
    """
    cap = max(0, int(max_replay_positions or 0))
    hard = int(hard_max_positions or 0)
    if hard > 0:
        if cap > hard and not allow_above_hard_max:
            raise ValueError(
                f"max_replay_positions={cap} exceeds replay_hard_max_positions={hard}; "
                "set replay_allow_above_hard_max=true to override explicitly"
            )
        if not allow_above_hard_max:
            cap = min(cap, hard)
    return cap


def generation_inventory(generation_rows: dict) -> list:
    """Build ``ReplayGeneration`` records from a ``{iteration: rows}`` mapping."""
    return [ReplayGeneration(insertion_iteration=int(k), available_rows=int(v)) for k, v in generation_rows.items()]
