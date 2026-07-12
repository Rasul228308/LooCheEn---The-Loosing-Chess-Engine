"""Generate one Fairy-Stockfish Antichess game at depth 12 and print PGN."""

import subprocess
import sys
import time

import chess
import chess.variant

ENGINE = "engines/fairy-stockfish.exe"
DEPTH = 12


def send(proc, cmd):
    proc.stdin.write(cmd + "\n")
    proc.stdin.flush()


def read_until(proc, keyword, timeout=60):
    start = time.time()
    lines = []
    while time.time() - start < timeout:
        line = proc.stdout.readline()
        if not line:
            time.sleep(0.001)
            continue
        lines.append(line)
        if keyword in line:
            return lines
    raise TimeoutError(f"Timeout waiting for {keyword!r} after {timeout}s")


proc = subprocess.Popen(
    [ENGINE],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    bufsize=1,
)
try:
    send(proc, "uci")
    read_until(proc, "uciok")
    send(proc, "setoption name UCI_Variant value giveaway")
    send(proc, "isready")
    read_until(proc, "readyok")
    print("[Engine ready — Antichess (giveaway) variant, depth 12]", file=sys.stderr)

    board = chess.variant.AntichessBoard()
    moves_played = []
    move_count = 0

    while True:
        if board.is_game_over():
            result_str = board.result()
            break
        if move_count >= 160:
            result_str = "1/2-1/2"
            break

        fen = board.fen()
        send(proc, f"position fen {fen}")
        send(proc, f"go depth {DEPTH}")

        bestmove = None
        for line in read_until(proc, "bestmove"):
            if line.startswith("bestmove"):
                parts = line.strip().split()
                if len(parts) >= 2 and parts[1] != "(none)":
                    bestmove = parts[1]
                break

        if bestmove is None:
            result_str = "1/2-1/2"
            break

        try:
            move = chess.Move.from_uci(bestmove)
        except ValueError:
            result_str = "1/2-1/2"
            break

        if move not in board.legal_moves:
            result_str = "1/2-1/2"
            break

        moves_played.append(bestmove)
        board.push(move)
        move_count += 1

    # Build PGN
    pgn_lines = []
    pgn_lines.append('[Event "Fairy-Stockfish Antichess Self-Play"]')
    pgn_lines.append('[Site "BetaChess"]')
    pgn_lines.append(f'[Date "{time.strftime("%Y.%m.%d")}"]')
    pgn_lines.append('[Round "-"]')
    pgn_lines.append('[White "Fairy-Stockfish (depth 12)"]')
    pgn_lines.append('[Black "Fairy-Stockfish (depth 12)"]')
    pgn_lines.append(f'[Result "{result_str}"]')
    pgn_lines.append('[Variant "Antichess"]')
    pgn_lines.append(f'[Depth "{DEPTH}"]')
    pgn_lines.append(f'[PlyCount "{move_count}"]')
    pgn_lines.append("")

    # Format moves
    move_text = ""
    for i, m in enumerate(moves_played):
        if i % 2 == 0:
            move_text += f"{i // 2 + 1}. {m}"
        else:
            move_text += f" {m} "
    move_text += result_str
    pgn_lines.append(move_text)

    pgn = "\n".join(pgn_lines)
    print(pgn)
    print(f"\nGame stats: {move_count} plies, result={result_str}", file=sys.stderr)

finally:
    send(proc, "quit")
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
