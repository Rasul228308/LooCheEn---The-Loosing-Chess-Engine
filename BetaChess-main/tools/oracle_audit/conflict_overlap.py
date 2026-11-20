#!/usr/bin/env python3
"""Contract checks for human/oracle conflicts and train/eval overlap.

The earlier version compared a generic history label string.  That is not an
identity: two different prologs can both be labelled "proof_path".  This
version requires a validated context schema and fails closed when any required
field is missing.

Run:
    /home/youpiter/work/venv/bin/python conflict_overlap.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class InsufficientContext(Exception):
    pass


def board_key(fen: str) -> str:
    """Raw board identity: FEN fields 1-4, counters excluded."""
    fields = fen.split()
    if len(fields) < 4:
        raise ValueError(f"not a FEN: {fen!r}")
    return " ".join(fields[:4])


REQUIRED_CONTEXT = ("ruleset_id", "history_scope", "history_digest", "halfmove_clock")


def validate_context(row: dict) -> dict:
    missing = [name for name in REQUIRED_CONTEXT if row.get(name) is None]
    if "fen" not in row:
        missing.append("fen")
    if missing:
        raise InsufficientContext(f"missing required context: {sorted(set(missing))}")
    scope = row["history_scope"]
    if scope == "proof_path":
        if not row.get("proof_path_id"):
            raise InsufficientContext("proof_path requires proof_path_id")
    elif scope == "game_path":
        if not row.get("game_id"):
            raise InsufficientContext("game_path requires game_id")
    else:
        raise InsufficientContext(f"unsupported history_scope {scope!r}")
    if not isinstance(row["halfmove_clock"], int) or row["halfmove_clock"] < 0:
        raise InsufficientContext("halfmove_clock must be a non-negative int")
    if not isinstance(row["history_digest"], str) or len(row["history_digest"]) != 64:
        raise InsufficientContext("history_digest must be sha256 hex")
    return {
        "ruleset_id": row["ruleset_id"],
        "board_key": board_key(row["fen"]),
        "history_scope": scope,
        "history_digest": row["history_digest"],
        "halfmove_clock": row["halfmove_clock"],
        "proof_path_id": row.get("proof_path_id"),
        "game_id": row.get("game_id"),
    }


def context_key(row: dict) -> tuple:
    c = validate_context(row)
    return (
        c["ruleset_id"],
        c["board_key"],
        c["history_scope"],
        c["history_digest"],
        c["halfmove_clock"],
    )


def detect_value_conflicts(human_rows: list[dict], oracle_rows: list[dict]) -> dict:
    human_by_context = defaultdict(list)
    oracle_by_context = defaultdict(list)
    insufficient = []
    for label, rows, bucket in (
        ("human", human_rows, human_by_context),
        ("oracle", oracle_rows, oracle_by_context),
    ):
        for row in rows:
            try:
                bucket[context_key(row)].append(row)
            except InsufficientContext as exc:
                insufficient.append({"side": label, "source": row.get("source"), "reason": str(exc)})

    conflicts = []
    for key in sorted(set(human_by_context) & set(oracle_by_context)):
        for h in human_by_context[key]:
            for o in oracle_by_context[key]:
                if h["wdl_stm"] != o["wdl_stm"]:
                    conflicts.append(
                        {
                            "ruleset_id": key[0],
                            "board_key": key[1],
                            "history_scope": key[2],
                            "history_digest": key[3],
                            "halfmove_clock": key[4],
                            "human_wdl_stm": h["wdl_stm"],
                            "oracle_wdl_stm": o["wdl_stm"],
                            "human_source": h.get("source"),
                            "oracle_source": o.get("source"),
                        }
                    )

    # Same board, different context: not a valid conflict comparison.
    human_by_board = defaultdict(list)
    oracle_by_board = defaultdict(list)
    for row in human_rows:
        try:
            human_by_board[board_key(row["fen"])].append(row)
        except ValueError:
            pass
    for row in oracle_rows:
        try:
            oracle_by_board[board_key(row["fen"])].append(row)
        except ValueError:
            pass
    uncomparable = []
    for board in sorted(set(human_by_board) & set(oracle_by_board)):
        for h in human_by_board[board]:
            for o in oracle_by_board[board]:
                reasons = []
                if h.get("ruleset_id") != o.get("ruleset_id"):
                    reasons.append("RULESET_MISMATCH")
                if h.get("history_digest") != o.get("history_digest"):
                    reasons.append("HISTORY_MISMATCH")
                if h.get("history_scope") != o.get("history_scope"):
                    reasons.append("SCOPE_MISMATCH")
                if h.get("halfmove_clock") != o.get("halfmove_clock"):
                    reasons.append("CLOCK_MISMATCH")
                if reasons:
                    uncomparable.append(
                        {
                            "board_key": board,
                            "reasons": reasons,
                            "human_history": h.get("history_scope"),
                            "oracle_history": o.get("history_scope"),
                        }
                    )

    return {
        "conflict_count": len(conflicts),
        "conflicts": conflicts,
        "insufficient_context_count": len(insufficient),
        "insufficient_context": insufficient,
        "uncomparable_count": len(uncomparable),
        "uncomparable": uncomparable,
    }


def detect_transposition_overlap(train_rows: list[dict], eval_rows: list[dict]) -> dict:
    """Same raw board+side in train and eval is leakage, regardless of history."""
    train_by_board = defaultdict(list)
    eval_by_board = defaultdict(list)
    for row in train_rows:
        train_by_board[board_key(row["fen"])].append(row)
    for row in eval_rows:
        eval_by_board[board_key(row["fen"])].append(row)
    overlap = []
    for board in sorted(set(train_by_board) & set(eval_by_board)):
        overlap.append(
            {
                "board_key": board,
                "train_sources": sorted({str(r.get("source")) for r in train_by_board[board]}),
                "eval_sources": sorted({str(r.get("source")) for r in eval_by_board[board]}),
            }
        )
    train_families = {r.get("proof_family") for r in train_rows if r.get("proof_family")}
    eval_families = {r.get("proof_family") for r in eval_rows if r.get("proof_family")}
    return {
        "position_overlap_count": len(overlap),
        "position_overlap": overlap,
        "family_overlap": sorted(train_families & eval_families),
    }


def detect_input_overlap(train_rows: list[dict], eval_rows: list[dict]) -> dict:
    """Check encoded model input and enabled-symmetry identity, not just FEN."""
    missing = [
        row.get("source")
        for row in train_rows + eval_rows
        if not row.get("input_hash") or not row.get("symmetry_hash")
    ]
    if missing:
        return {"status": "NOT_CHECKED", "missing_rows": len(missing)}
    train_inputs = {r["input_hash"] for r in train_rows}
    eval_inputs = {r["input_hash"] for r in eval_rows}
    train_sym = {r["symmetry_hash"] for r in train_rows}
    eval_sym = {r["symmetry_hash"] for r in eval_rows}
    return {
        "status": "CHECKED",
        "input_overlap_count": len(train_inputs & eval_inputs),
        "symmetry_overlap_count": len(train_sym & eval_sym),
    }


def component_size_report(rows: list[dict]) -> dict:
    """Measure board-key connected components; do not use them to assign splits."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    rows_by_family = defaultdict(list)
    for row in rows:
        if row.get("proof_family") and row.get("fen"):
            rows_by_family[row["proof_family"]].append(board_key(row["fen"]))
    families = sorted(rows_by_family)
    for fam in families:
        find(fam)
    key_to_families = defaultdict(set)
    for fam, keys in rows_by_family.items():
        for key in keys:
            key_to_families[key].add(fam)
    for fam_set in key_to_families.values():
        fams = sorted(fam_set)
        for fam in fams[1:]:
            union(fams[0], fam)
    comp = defaultdict(list)
    for fam in families:
        comp[find(fam)].append(fam)
    sizes = sorted((len(v) for v in comp.values()), reverse=True)
    return {
        "families": len(families),
        "components": len(sizes),
        "largest_component": sizes[0] if sizes else 0,
        "component_sizes": sizes,
        "warning": "giant_component" if sizes and sizes[0] > max(2, len(families) // 2) else None,
    }


def unseen_state_split(train_rows: list[dict], eval_rows: list[dict]) -> dict:
    """Remove train rows whose raw board key appears in evaluation."""
    eval_keys = {board_key(r["fen"]) for r in eval_rows}
    kept = [r for r in train_rows if board_key(r["fen"]) not in eval_keys]
    removed = [r for r in train_rows if board_key(r["fen"]) in eval_keys]
    return {"kept": kept, "removed": removed, "removed_count": len(removed)}


def _fixture_rows() -> tuple[list[dict], list[dict], list[dict]]:
    meta = json.loads((ROOT / "fixture" / "e3c6_white_win_2ply.json").read_text())
    base = {
        "ruleset_id": meta["ruleset_id"],
        "history_scope": "proof_path",
        "history_digest": meta["history_digest"],
        "proof_path_id": meta["path_id"],
        "halfmove_clock": meta["root_halfmove_clock"],
        "input_hash": "input-fixture-root",
        "symmetry_hash": "sym-fixture-root",
    }
    human = [dict(base, fen=meta["root_fen"], wdl_stm=1, source="human:fixture", proof_family="e3c6")]
    oracle = [dict(base, fen=meta["root_fen"], wdl_stm=1, source="oracle:e3c6", proof_family="e3c6")]
    train = [dict(oracle[0])]
    eval_ = [
        dict(
            base,
            fen=meta["black_reply_fen"],
            wdl_stm=-1,
            halfmove_clock=meta["black_reply_halfmove_clock"],
            source="oracle:e3c6",
            proof_family="e3c6",
            input_hash="input-fixture-reply",
            symmetry_hash="sym-fixture-reply",
        )
    ]
    return human, oracle, train + eval_


def _selftest() -> None:
    human, oracle, rows = _fixture_rows()
    result = detect_value_conflicts(human, oracle)
    assert result["conflict_count"] == 0, result
    assert result["insufficient_context_count"] == 0, result

    conflict_oracle = [dict(oracle[0], wdl_stm=-1)]
    result = detect_value_conflicts(human, conflict_oracle)
    assert result["conflict_count"] == 1, result
    assert result["conflicts"][0]["human_wdl_stm"] == 1

    # Same board and scope, different exact prolog: not the same history.
    digest_oracle = [dict(oracle[0], history_digest="0" * 64)]
    result = detect_value_conflicts(human, digest_oracle)
    assert result["conflict_count"] == 0, result
    assert result["uncomparable_count"] == 1, result
    assert "HISTORY_MISMATCH" in result["uncomparable"][0]["reasons"], result

    # Missing required history fields must fail closed, not compare as equal.
    missing = [dict(oracle[0])]
    missing[0].pop("history_digest")
    result = detect_value_conflicts(human, missing)
    assert result["conflict_count"] == 0, result
    assert result["insufficient_context_count"] == 1, result

    # Different rulesets are not comparable.
    rules_oracle = [dict(oracle[0], ruleset_id="lichess_antichess_symmetric_v1")]
    result = detect_value_conflicts(human, rules_oracle)
    assert result["conflict_count"] == 0, result
    assert "RULESET_MISMATCH" in result["uncomparable"][0]["reasons"], result

    # Raw board overlap and encoded-input overlap are separate checks.
    train = [dict(oracle[0])]
    eval_same = [dict(oracle[0], source="eval:leak")]
    result = detect_transposition_overlap(train, eval_same)
    assert result["position_overlap_count"] == 1, result
    result = detect_input_overlap(train, eval_same)
    assert result["status"] == "CHECKED" and result["input_overlap_count"] == 1, result
    result = detect_input_overlap(train, [dict(eval_same[0], input_hash=None)])
    assert result["status"] == "NOT_CHECKED", result

    # Component measurement is diagnostic, not a split assignment.
    shared = [
        {"proof_family": "f1", "fen": "8/8/8/8/8/8/8/K6k w - - 0 1"},
        {"proof_family": "f2", "fen": "8/8/8/8/8/8/8/K6k w - - 0 1"},
        {"proof_family": "f3", "fen": "8/8/8/8/8/8/8/K6k w - - 0 1"},
    ]
    result = component_size_report(shared)
    assert result["largest_component"] == 3, result
    assert result["warning"] == "giant_component", result

    print("PASS conflict: same exact context, same WDL")
    print("PASS conflict: same exact context, opposite WDL")
    print("PASS different prolog digest is uncomparable, not identical history")
    print("PASS missing history context fails closed")
    print("PASS ruleset mismatch is uncomparable")
    print("PASS raw-board and encoded-input overlap are separate checks")
    print("PASS component measurement flags giant components without assigning splits")


if __name__ == "__main__":
    _selftest()
