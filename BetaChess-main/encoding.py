import chess
import chess.variant
import numpy as np

INPUT_CHANNELS = 16
MOVE_REPRESENTATION_SIZE = 8 * 8 * 73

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


def encode_board(board):
    """
    Encode a board to an 8x8x16 tensor.

    Channels:
    0-11: piece positions (6 piece types x 2 colors)
    12: side to move (1 for White, 0 for Black)
    13: mandatory capture indicator for Antichess
    14: halfmove clock normalized to 0-1
    15: en-passant target square
    """
    encoded = np.zeros([8, 8, INPUT_CHANNELS], dtype=np.float32)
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

    if piece in [chess.ROOK, chess.BISHOP, chess.QUEEN, chess.KING] or (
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

    if idx < 7:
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
