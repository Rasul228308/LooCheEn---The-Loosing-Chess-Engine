import chess
import chess.variant
import numpy as np

INPUT_CHANNELS = 16
MOVE_REPRESENTATION_SIZE = 8 * 8 * 73

# Bump this whenever the action-encoding or board-encoding contract changes.
# Checkpoints and training data must carry a matching `encoding_version` so a
# mismatched model/data pair is rejected instead of silently mis-trained.
# v1: king promotion moved off the queen alias onto pawn knight planes 56/57/58.
ENCODING_VERSION = 1

UNDERPROMOTION_TO_IDX = {chess.ROOK: 0, chess.KNIGHT: 1, chess.BISHOP: 2}
IDX_TO_UNDERPROMOTION = {0: chess.ROOK, 1: chess.KNIGHT, 2: chess.BISHOP}

KNIGHT_MOVEMENT_DXDY_TO_IDX = {
    (2, -1): 0,
    (2, 1): 1,
    (1, -2): 2,
    (-1, -2): 3,
    (-2, 1): 4,
    (-2, -1): 5,
    (-1, 2): 6,
    (1, 2): 7,
}
KNIGHT_MOVEMENT_IDX_TO_DXDY = [
    (2, -1),
    (2, 1),
    (1, -2),
    (-1, -2),
    (-2, 1),
    (-2, -1),
    (-1, 2),
    (1, 2),
]


def encode_board(board, out=None):
    """
    Encode a board to an 8x8x16 tensor.

    If `out` is provided, it must be a (8, 8, 16) float32 array that
    will be filled in-place.  Otherwise a new array is allocated.

    Channels:
    0-11: piece positions (6 piece types x 2 colors)
    12: side to move (1 for White, 0 for Black)
    13: mandatory capture indicator for Antichess
    14: halfmove clock normalized to 0-1
    15: en-passant target square
    """
    if out is None:
        encoded = np.zeros([8, 8, INPUT_CHANNELS], dtype=np.float32)
    else:
        out.fill(0)
        encoded = out
    encoder_dict = {
        "R": 0,
        "N": 1,
        "B": 2,
        "Q": 3,
        "K": 4,
        "P": 5,
        "r": 6,
        "n": 7,
        "b": 8,
        "q": 9,
        "k": 10,
        "p": 11,
    }

    for square, piece in board.piece_map().items():
        rank, file = chess.square_rank(square), chess.square_file(square)
        encoded[rank, file, encoder_dict[piece.symbol()]] = 1.0

    encoded[:, :, 12] = 1.0 if board.turn == chess.WHITE else 0.0

    has_captures = next(board.generate_legal_captures(), None) is not None
    encoded[:, :, 13] = 1.0 if has_captures else 0.0

    encoded[:, :, 14] = min(board.halfmove_clock / 100.0, 1.0)

    if board.ep_square is not None:
        rank, file = chess.square_rank(board.ep_square), chess.square_file(board.ep_square)
        encoded[rank, file, 15] = 1.0

    return encoded


def decode_board(encoded):
    """Decode an 8x8x16 tensor back to an Antichess board."""
    decoder_dict = {
        0: "R",
        1: "N",
        2: "B",
        3: "Q",
        4: "K",
        5: "P",
        6: "r",
        7: "n",
        8: "b",
        9: "q",
        10: "k",
        11: "p",
    }

    board = chess.variant.AntichessBoard.empty()

    piece_positions = np.argwhere(encoded[:, :, :12] == 1)
    for rank, file, channel in piece_positions:
        board.set_piece_at(
            chess.square(int(file), int(rank)),
            chess.Piece.from_symbol(decoder_dict[int(channel)]),
        )

    if encoded.shape[2] > 12:
        board.turn = bool(encoded[:, :, 12].mean() >= 0.5)
    if encoded.shape[2] > 14:
        board.halfmove_clock = int(round(float(encoded[:, :, 14].max()) * 100))
    if encoded.shape[2] > 15 and encoded[:, :, 15].max() > 0:
        ep_rank, ep_file = np.unravel_index(np.argmax(encoded[:, :, 15]), (8, 8))
        board.ep_square = chess.square(int(ep_file), int(ep_rank))

    return board


def encode_action(move, board):
    """Encode chess move to a single integer in [0, 4671]."""
    from_square = move.from_square
    to_square = move.to_square
    promotion = move.promotion

    from_row, from_col = from_square >> 3, from_square & 7
    to_row, to_col = to_square >> 3, to_square & 7

    dx, dy = to_row - from_row, to_col - from_col
    piece = board.piece_type_at(from_square)
    idx = None

    if piece == chess.PAWN and promotion == chess.KING:
        # King promotion has no plane in the 73-plane action space. Reuse the
        # otherwise-illegal pawn knight planes 56..58 for K promotions:
        # straight, capture-left, capture-right. This keeps 4672 actions and
        # checkpoint shapes unchanged while making K distinct from Q.
        if abs(dx) == 1 and dy == 0:
            idx = 56
        elif abs(dx) == 1 and dy == -1:
            idx = 57
        elif abs(dx) == 1 and dy == 1:
            idx = 58
    elif piece in [chess.ROOK, chess.BISHOP, chess.QUEEN, chess.KING] or (
        piece == chess.PAWN and promotion in [None, chess.QUEEN]
    ):
        if dx != 0 and dy == 0:
            idx = 7 + dx if dx < 0 else 6 + dx
        elif dx == 0 and dy != 0:
            idx = 21 + dy if dy < 0 else 20 + dy
        elif dx == dy:
            idx = 35 + dx if dx < 0 else 34 + dx
        elif dx == -dy:
            idx = 49 + dx if dx < 0 else 48 + dx
    elif piece == chess.KNIGHT:
        idx = 56 + KNIGHT_MOVEMENT_DXDY_TO_IDX[(dx, dy)]
    elif piece == chess.PAWN and to_row in [0, 7] and promotion is not None:
        if abs(dx) == 1 and dy == 0:
            idx = 64 + UNDERPROMOTION_TO_IDX[promotion]
        elif abs(dx) == 1 and dy == -1:
            idx = 67 + UNDERPROMOTION_TO_IDX[promotion]
        elif abs(dx) == 1 and dy == 1:
            idx = 70 + UNDERPROMOTION_TO_IDX[promotion]

    if idx is None:
        raise ValueError(f"Cannot encode move {move.uci()} from board {board.fen()}")

    return ((from_row * 8) + from_col) * 73 + idx


def decode_action(encoded, board):
    """Decode a single integer in [0, 4671] back to a chess move."""
    from_square_index, idx = divmod(int(encoded), 73)
    from_row, from_col = divmod(from_square_index, 8)

    from_square = (from_row << 3) + from_col
    promotion = None

    def calculate_to_square(dx, dy):
        to_row = from_row + dx
        to_col = from_col + dy
        return (to_row << 3) + to_col

    piece = board.piece_type_at(from_square)

    if piece == chess.PAWN and 56 <= idx < 59:
        # Pawn promotion to King reuses the pawn-irrelevant knight planes.
        dx = 1 if board.turn == chess.WHITE else -1
        dy = [0, -1, 1][idx - 56]
        promotion = chess.KING
    elif idx < 7:
        dx = idx - 7
        dy = 0
    elif idx < 14:
        dx = idx - 6
        dy = 0
    elif idx < 21:
        dx = 0
        dy = idx - 21
    elif idx < 28:
        dx = 0
        dy = idx - 20
    elif idx < 35:
        dx = dy = idx - 35
    elif idx < 42:
        dx = dy = idx - 34
    elif idx < 49:
        dx = idx - 49
        dy = -dx
    elif idx < 56:
        dx = idx - 48
        dy = -dx
    elif idx < 64:
        dx, dy = KNIGHT_MOVEMENT_IDX_TO_DXDY[idx - 56]
    else:
        dx = 1 if board.turn == chess.WHITE else -1
        dy = [0, -1, 1][((idx - 64) // 3) % 3]
        promotion = IDX_TO_UNDERPROMOTION[(idx - 64) % 3]

    to_row = from_row + dx
    if piece == chess.PAWN and promotion is None and to_row in [0, 7]:
        promotion = chess.QUEEN

    to_square = calculate_to_square(dx, dy)
    return chess.Move(from_square, to_square, promotion=promotion)


def legal_action_indices(board):
    """Return encoded move ids for the current board's legal moves."""
    return [encode_action(move, board) for move in board.legal_moves]


def flip_board_lr(encoded):
    """
    Mirror a (8,8,16) encoded board left-to-right (file a↔h).
    """
    result = np.copy(encoded)
    result = result[:, ::-1, :]
    # Swap white/black piece channels: 0-5 ↔ 6-11
    result[:, :, 0:6], result[:, :, 6:12] = (
        result[:, :, 6:12].copy(),
        result[:, :, 0:6].copy(),
    )
    return result


def flip_policy_lr(policy, board=None):
    """
    Transform a policy vector (4672,) to match an L/R-flipped board.
    After mirroring and colour swapping the board, the side-to-move's pieces
    occupy the opponent's original ranks.  Therefore both file and rank
    of every from_square must flip: (row, col) → (7-row, 7-col).

    ``board`` is required to disambiguate pawn king-promotion planes 56..58
    from knight planes 56..63.  The old no-board path could silently map a K
    promotion onto a knight plane, so it now raises instead of guessing.
    """
    if board is None:
        raise ValueError(
            "flip_policy_lr requires the source board; the legacy no-board "
            "path is not safe for king-promotion planes 56..58"
        )
    flipped = np.zeros_like(policy)
    for from_row in range(8):
        for from_col in range(8):
            flipped_row = 7 - from_row
            flipped_col = 7 - from_col
            from_idx_orig = (from_row * 8 + from_col) * 73
            from_idx_flip = (flipped_row * 8 + flipped_col) * 73
            piece_type = board.piece_type_at(from_row * 8 + from_col)
            for dir_idx in range(73):
                orig_val = policy[from_idx_orig + dir_idx]
                if orig_val == 0.0:
                    continue
                flipped_dir = mirror_direction(dir_idx, piece_type)
                flipped[from_idx_flip + flipped_dir] = orig_val
    total = flipped.sum()
    if total > 0:
        flipped /= total
    return flipped


def mirror_direction(idx, piece_type=None):
    """
    Map a direction index (0-72) to its left-right mirror.
    Because from_square also flips rank, both dx and dy change sign.

    Planes 56..58 are shared: pawn promotions to king use them, while knights
    use 56..63.  Pass ``piece_type`` to disambiguate.  With no piece type, the
    legacy knight mapping is retained for compatibility.
    """
    # idx 0-6: northwards (dx<0) ↔ southwards (dx>0): 0↔7, 1↔8, …
    if 0 <= idx <= 6:
        return 7 + (idx - 0)
    # idx 7-13: southwards (dx>0) ↔ northwards
    if 7 <= idx <= 13:
        return 0 + (idx - 7)
    # idx 14-20: westwards (dy<0) → eastwards (dy>0)
    if 14 <= idx <= 20:
        return 21 + (idx - 14)
    # idx 21-27: eastwards (dy>0) → westwards
    if 21 <= idx <= 27:
        return 14 + (idx - 21)
    # idx 28-34: NW (dx<0, dy<0) → SE (dx>0, dy>0)
    if 28 <= idx <= 34:
        return 35 + (idx - 28)
    # idx 35-41: SE (dx>0, dy>0) → NW
    if 35 <= idx <= 41:
        return 28 + (idx - 35)
    # idx 42-48: NE (dx<0, dy>0) → SW (dx>0, dy<0)
    if 42 <= idx <= 48:
        return 49 + (idx - 42)
    # idx 49-55: SW (dx>0, dy<0) → NE
    if 49 <= idx <= 55:
        return 42 + (idx - 49)
    # idx 56-58: Pawn king promotions – straight stays, captures swap.
    if piece_type == chess.PAWN and 56 <= idx <= 58:
        return {56: 56, 57: 58, 58: 57}[idx]
    # idx 56-63: Knight moves – both dx and dy flip sign
    if 56 <= idx <= 63:
        dx, dy = KNIGHT_MOVEMENT_IDX_TO_DXDY[idx - 56]
        return 56 + KNIGHT_MOVEMENT_DXDY_TO_IDX[(-dx, -dy)]
    # idx 64-72: Pawn underpromotions – from_square rank flip handles dx,
    # so only dy needs mirroring
    if 64 <= idx <= 66:
        return idx
    if 67 <= idx <= 69:
        return 70 + (idx - 67)
    if 70 <= idx <= 72:
        return 67 + (idx - 70)
    return idx


def mirror_action_index(action_idx, piece_type=None):
    """Return the action index for an L/R + colour-swapped board."""
    from_idx = action_idx // 73
    dir_idx = action_idx % 73
    from_row = from_idx // 8
    from_col = from_idx % 8
    flipped_row = 7 - from_row
    flipped_col = 7 - from_col
    flipped_from = (flipped_row * 8 + flipped_col) * 73
    flipped_dir = mirror_direction(dir_idx, piece_type)
    return flipped_from + flipped_dir
