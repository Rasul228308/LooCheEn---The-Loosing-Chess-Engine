#!/usr/bin/env python
"""
Download and import all Antichess games played by VariantsBot on Lichess.
Merges resulting NPZ shards into the existing datasets/human_antichess_strict/ directory.

Weights are 1.5x the existing filter_dataset.py defaults to reflect VariantsBot's
high-quality engine play: policy=0.45, value=0.15 (vs 0.3/0.1).
"""

import json
import os
import shutil
import sys
import time
import urllib.request

import chess
import chess.pgn
import chess.variant
import numpy as np

import encoding

# ── settings ──

USERNAME = "VariantsBot"
PERF_TYPE = "antichess"
OUTPUT_DIR = "datasets/human_antichess_strict"
SHARD_SIZE = 10000
POLICY_WEIGHT = 0.45  # 1.5x filter_dataset.py default (0.3)
VALUE_WEIGHT = 0.15  # 1.5x filter_dataset.py default (0.1)
MIN_PLIES = 12
DOWNLOAD_CHUNK_SIZE = 65536
TEMP_PGN = "datasets/variantsbot_antichess.pgn"


def parse_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def white_result_value(result):
    if result == "1-0":
        return 1.0
    if result == "0-1":
        return -1.0
    return 0.0


def game_to_rows(game, policy_weight, value_weight):
    result_value = white_result_value(game.headers.get("Result", "*"))
    board = chess.variant.AntichessBoard()
    rows = []

    for move in game.mainline_moves():
        if move not in board.legal_moves:
            return []

        side_value = result_value if board.turn == chess.WHITE else -result_value
        try:
            move_index = encoding.encode_action(move, board)
        except (ValueError, KeyError):
            return []

        rows.append(
            {
                "state": encoding.encode_board(board),
                "move_index": move_index,
                "value": side_value,
                "source": "lichess",
                "policy_weight": policy_weight,
                "value_weight": value_weight,
            }
        )
        board.push(move)

    return rows


def write_npz_shard(rows, output_dir, shard_index):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"lichess_shard_{shard_index:06d}.npz")

    states = np.asarray([row["state"] for row in rows], dtype=np.float32)
    moves = np.asarray([row["move_index"] for row in rows], dtype=np.int32)
    values = np.asarray([row["value"] for row in rows], dtype=np.float32)
    sources = np.full(len(rows), "lichess")
    policy_weights = np.asarray([row["policy_weight"] for row in rows], dtype=np.float32)
    value_weights = np.asarray([row["value_weight"] for row in rows], dtype=np.float32)

    np.savez_compressed(
        path,
        states=states,
        moves=moves,
        values=values,
        sources=sources,
        policy_weights=policy_weights,
        value_weights=value_weights,
    )
    return path


def download_games_pgn(username, perf_type, output_path):
    url = f"https://lichess.org/api/games/user/{username}"
    params = urllib.parse.urlencode(
        {
            "perfType": perf_type,
            "opening": "true",
            "tags": "true",
            "clocks": "false",
            "evals": "false",
            "rated": "false",
        }
    )
    full_url = f"{url}?{params}"

    headers = {"Accept": "application/x-chess-pgn"}

    print(f"Downloading games from: {full_url}")
    print(f"Accept header: {headers['Accept']}")

    req = urllib.request.Request(full_url, headers=headers)

    total_bytes = 0
    with urllib.request.urlopen(req, timeout=600) as resp, open(output_path, "wb") as out:
        while True:
            chunk = resp.read(DOWNLOAD_CHUNK_SIZE)
            if not chunk:
                break
            out.write(chunk)
            total_bytes += len(chunk)
            sys.stdout.write(f"\r  Downloaded: {total_bytes / 1048576:.1f} MB")
            sys.stdout.flush()

    size_mb = total_bytes / 1048576.0
    print(f"\n  Done. {size_mb:.1f} MB saved to {output_path}")
    return size_mb


def count_games_in_pgn(pgn_path):
    count = 0
    with open(pgn_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("[Event "):
                count += 1
    return count


def game_is_acceptable(game, min_plies):
    headers = game.headers
    if headers.get("Variant", "").lower() != "antichess":
        return False

    result = headers.get("Result", "*")
    if result not in {"1-0", "0-1", "1/2-1/2"}:
        return False

    return not sum(1 for _ in game.mainline_moves()) < min_plies


def process_pgn(pgn_path, output_dir, shard_size, policy_weight, value_weight, min_plies):
    shard_rows = []
    shard_index = 0
    scanned = 0
    accepted_games = 0
    rejected_variant = 0
    rejected_result = 0
    rejected_short = 0
    rejected_bad_moves = 0
    total_positions = 0
    written_paths = []

    print(f"\nProcessing PGN: {pgn_path}")

    with open(pgn_path, encoding="utf-8", errors="replace") as handle:
        while True:
            game = chess.pgn.read_game(handle)
            if game is None:
                break

            scanned += 1
            if scanned % 1000 == 0:
                sys.stdout.write(f"\r  Scanned: {scanned}  |  Accepted: {accepted_games}")
                sys.stdout.flush()

            if not game_is_acceptable(game, min_plies):
                headers = game.headers
                if headers.get("Variant", "").lower() != "antichess":
                    rejected_variant += 1
                elif headers.get("Result", "*") not in {"1-0", "0-1", "1/2-1/2"}:
                    rejected_result += 1
                else:
                    rejected_short += 1
                continue

            rows = game_to_rows(game, policy_weight, value_weight)
            if not rows:
                rejected_bad_moves += 1
                continue

            accepted_games += 1
            total_positions += len(rows)
            shard_rows.extend(rows)

            while len(shard_rows) >= shard_size:
                chunk = shard_rows[:shard_size]
                p = write_npz_shard(chunk, output_dir, shard_index)
                written_paths.append(p)
                shard_index += 1
                shard_rows = shard_rows[shard_size:]

    if shard_rows:
        p = write_npz_shard(shard_rows, output_dir, shard_index)
        written_paths.append(p)
        shard_index += 1

    counts = {
        "scanned": scanned,
        "accepted_games": accepted_games,
        "rejected_variant": rejected_variant,
        "rejected_result": rejected_result,
        "rejected_short": rejected_short,
        "rejected_bad_moves": rejected_bad_moves,
        "total_positions": total_positions,
        "shards": len(written_paths),
    }
    return written_paths, counts


def merge_into_existing(temp_dir, target_dir):
    os.makedirs(target_dir, exist_ok=True)

    # Find highest existing shard index
    import glob as _glob

    existing = sorted(_glob.glob(os.path.join(target_dir, "lichess_shard_*.npz")))
    if existing:
        last = existing[-1]
        base = os.path.basename(last)
        # Parse index from "lichess_shard_XXXXXX.npz"
        try:
            next_idx = int(base.split("_")[2].split(".")[0]) + 1
        except (IndexError, ValueError):
            next_idx = 0
    else:
        next_idx = 0

    print(f"\nMerging into existing shards. Next index: {next_idx:06d}")

    # Move and rename temp shards
    temp_shards = sorted(_glob.glob(os.path.join(temp_dir, "lichess_shard_*.npz")))
    moved = []
    for src in temp_shards:
        dst = os.path.join(target_dir, f"lichess_shard_{next_idx:06d}.npz")
        shutil.move(src, dst)
        moved.append(dst)
        print(f"  {os.path.basename(src)} -> {os.path.basename(dst)}")
        next_idx += 1

    # Clean temp dir
    try:
        shutil.rmtree(temp_dir)
    except OSError:
        pass

    return moved


def audit_shards(target_dir):
    """Validate all shards in the target directory."""
    import glob as _glob

    shard_files = sorted(_glob.glob(os.path.join(target_dir, "lichess_shard_*.npz")))
    print(f"\n{'=' * 60}")
    print(f"AUDIT: {len(shard_files)} shards in {target_dir}")
    print(f"{'=' * 60}")

    issues = []
    total_positions = 0
    sources_seen = set()
    move_min = float("inf")
    move_max = -1
    value_vals = set()
    broken_shards = []

    for _i, sf in enumerate(shard_files):
        try:
            data = np.load(sf, allow_pickle=True, encoding="latin1")
            states = data["states"]
            moves = data["moves"]
            values = data["values"]
            sources = data["sources"]
            policy_weights = data["policy_weights"]
            value_weights = data["value_weights"]

            n = len(states)
            total_positions += n

            # Validate shapes
            if states.shape != (n, 8, 8, 16):
                issues.append(f"{os.path.basename(sf)}: bad states shape {states.shape}")
            if moves.shape != (n,):
                issues.append(f"{os.path.basename(sf)}: bad moves shape {moves.shape}")
            if values.shape != (n,):
                issues.append(f"{os.path.basename(sf)}: bad values shape {values.shape}")

            # Validate move indices
            move_min = min(move_min, int(moves.min()))
            move_max = max(move_max, int(moves.max()))
            if moves.min() < 0 or moves.max() >= 4672:
                issues.append(f"{os.path.basename(sf)}: move out of range [{moves.min()}, {moves.max()}]")

            # Check values
            for v in values:
                value_vals.add(round(float(v), 2))

            # Check sources
            for s in sources:
                sources_seen.add(str(s))

            # Check weights
            pw_vals = set()
            vw_vals = set()
            for pw in policy_weights:
                pw_vals.add(round(float(pw), 2))
            for vw in value_weights:
                vw_vals.add(round(float(vw), 2))

            # NaN check
            if np.any(np.isnan(states)):
                issues.append(f"{os.path.basename(sf)}: NaN in states")
            if np.any(np.isnan(values)):
                issues.append(f"{os.path.basename(sf)}: NaN in values")

            data.close()
        except Exception as e:
            issues.append(f"{os.path.basename(sf)}: FAILED to load - {e}")
            broken_shards.append(sf)

    print(f"  Total positions: {total_positions}")
    print(f"  Estimated games: ~{total_positions // 40} (assuming ~40 pos/game)")
    print(f"  Move index range: [{move_min}, {move_max}] (valid: [0, 4671])")
    print(f"  Value values: {sorted(value_vals)}")
    print(f"  Sources: {sorted(sources_seen)}")
    print(f"  Broken shards: {len(broken_shards)}")
    if issues:
        print(f"\n  ISSUES ({len(issues)}):")
        for issue in issues:
            print(f"    - {issue}")
    else:
        print("  All shards passed validation.")

    # Check _shard_state.json
    state_path = os.path.join(target_dir, "_shard_state.json")
    if os.path.exists(state_path):
        with open(state_path) as f:
            state = json.load(f)
        print(
            f"\n  _shard_state.json: total_shards={state.get('total_shards')}, "
            f"consumed_shards={state.get('consumed_shards')}"
        )
    else:
        print("\n  _shard_state.json: NOT PRESENT (will be auto-generated on next training run)")

    return {
        "total_positions": total_positions,
        "total_shards": len(shard_files),
        "broken_shards": len(broken_shards),
        "issues": len(issues),
    }


def main():
    t0 = time.time()

    # ── Step 1: Download ──
    print("=" * 60)
    print("STEP 1: Download VariantsBot Antichess games")
    print("=" * 60)

    os.makedirs("datasets", exist_ok=True)
    download_games_pgn(USERNAME, PERF_TYPE, TEMP_PGN)

    game_count = count_games_in_pgn(TEMP_PGN)
    print(f"  PGN header count = {game_count} games")

    if game_count == 0:
        print("ERROR: No games downloaded. Check VariantsBot account or Lichess API availability.")
        if os.path.exists(TEMP_PGN):
            os.remove(TEMP_PGN)
        return

    # ── Step 2: Process ──
    print(f"\n{'=' * 60}")
    print("STEP 2: Parse and encode positions")
    print(f"{'=' * 60}")
    print(f"  Policy weight: {POLICY_WEIGHT}  |  Value weight: {VALUE_WEIGHT}  |  Min plies: {MIN_PLIES}")

    temp_out_dir = os.path.join(OUTPUT_DIR, "temp_variantsbot")
    if os.path.exists(temp_out_dir):
        shutil.rmtree(temp_out_dir)

    written_paths, counts = process_pgn(
        TEMP_PGN,
        temp_out_dir,
        SHARD_SIZE,
        POLICY_WEIGHT,
        VALUE_WEIGHT,
        MIN_PLIES,
    )

    print(f"\n  Scanned: {counts['scanned']} games")
    print(f"  Accepted: {counts['accepted_games']} games")
    print(f"  Rejected (variant): {counts['rejected_variant']}")
    print(f"  Rejected (result): {counts['rejected_result']}")
    print(f"  Rejected (too short <{MIN_PLIES}p): {counts['rejected_short']}")
    print(f"  Rejected (bad moves): {counts['rejected_bad_moves']}")
    print(f"  Total positions: {counts['total_positions']}")
    print(f"  Shards written: {counts['shards']}")

    if counts["accepted_games"] == 0:
        print("\nERROR: No valid games after processing.")
        if os.path.exists(TEMP_PGN):
            os.remove(TEMP_PGN)
        return

    # ── Step 3: Merge ──
    print(f"\n{'=' * 60}")
    print("STEP 3: Merge into existing shards")
    print(f"{'=' * 60}")

    moved = merge_into_existing(temp_out_dir, OUTPUT_DIR)
    print(f"  Merged {len(moved)} shards into {OUTPUT_DIR}/")

    # ── Step 4: Delete _shard_state.json to trigger regeneration ──
    state_path = os.path.join(OUTPUT_DIR, "_shard_state.json")
    if os.path.exists(state_path):
        os.remove(state_path)
        print(f"  Deleted {state_path} (will auto-regenerate on next training run)")

    # ── Step 5: Audit ──
    print(f"\n{'=' * 60}")
    print("STEP 4: Audit all shards")
    print(f"{'=' * 60}")

    audit_results = audit_shards(OUTPUT_DIR)

    # ── Cleanup temp PGN ──
    if os.path.exists(TEMP_PGN):
        os.remove(TEMP_PGN)
        print(f"\n  Cleaned up: {TEMP_PGN}")

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"IMPORT COMPLETE in {elapsed:.0f}s")
    print(f"  Shards: {len(written_paths)} new + existing = {audit_results['total_shards']} total")
    print(f"  Total positions: {audit_results['total_positions']}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
