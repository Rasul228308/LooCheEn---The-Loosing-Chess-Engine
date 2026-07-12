// Encoding functions ported from `encoding.py`.
// encode_action: converts a UCI move and board state into a move index [0, 4671].
// encode_board: converts board state into 8x8x16 float32 array.

use crate::board::{square_col, square_row, AntichessBoard, Color, PieceType, UCIMove};

pub const INPUT_CHANNELS: usize = 16;
pub const MOVE_REPRESENTATION_SIZE: usize = 8 * 8 * 73;

/// Knight movement (dx, dy) -> index mapping. dx = row delta, dy = col delta.
const KNIGHT_MOVEMENTS: [(i32, i32); 8] = [
    (2, -1),
    (2, 1),
    (1, -2),
    (-1, -2),
    (-2, 1),
    (-2, -1),
    (-1, 2),
    (1, 2),
];

fn knight_movement_to_idx(dx: i32, dy: i32) -> Option<usize> {
    KNIGHT_MOVEMENTS
        .iter()
        .position(|&(kdx, kdy)| kdx == dx && kdy == dy)
}

/// Underpromotion piece -> index. ROOK=0, KNIGHT=1, BISHOP=2
fn underpromotion_to_idx(pt: PieceType) -> Option<usize> {
    match pt {
        PieceType::Rook => Some(0),
        PieceType::Knight => Some(1),
        PieceType::Bishop => Some(2),
        _ => None,
    }
}

/// Encode a move into an action index [0, 4671].
/// Returns None if the move cannot be encoded (e.g. unsupported promotion direction).
pub fn encode_action(m: &UCIMove, board: &AntichessBoard) -> Option<u16> {
    let from_row = square_row(m.from) as i32;
    let from_col = square_col(m.from) as i32;
    let to_row = square_row(m.to) as i32;
    let to_col = square_col(m.to) as i32;

    let dx = to_row - from_row;
    let dy = to_col - from_col;
    let dx_abs = dx.abs();
    let _dy_abs = dy.abs();

    let piece = board.piece_on(m.from)?;

    let dir_idx: usize = match piece.piece_type {
        PieceType::Rook | PieceType::Bishop | PieceType::Queen | PieceType::King => {
            if dx != 0 && dy == 0 {
                // Straight vertical
                if dx < 0 {
                    (7 + dx) as usize // North: dx in [-7, -1] -> idx [6, 0]
                } else {
                    (6 + dx) as usize // South: dx in [1, 7] -> idx [7, 13]
                }
            } else if dx == 0 && dy != 0 {
                if dy < 0 {
                    (21 + dy) as usize // West: dy in [-7, -1] -> idx [20, 14]
                } else {
                    (20 + dy) as usize // East: dy in [1, 7] -> idx [21, 27]
                }
            } else if dx == dy {
                if dx < 0 {
                    (35 + dx) as usize // NW: idx [34, 28]
                } else {
                    (34 + dx) as usize // SE: idx [35, 41]
                }
            } else if dx == -dy {
                if dx < 0 {
                    (49 + dx) as usize // NE: idx [48, 42]
                } else {
                    (48 + dx) as usize // SW: idx [49, 55]
                }
            } else {
                return None;
            }
        }
        PieceType::Knight => {
            let kidx = knight_movement_to_idx(dx, dy)?;
            56 + kidx
        }
        PieceType::Pawn => {
            // Normal pawn move (including queen/king promotion) treated as sliding
            if m.promotion.is_none()
                || m.promotion == Some(PieceType::Queen)
                || m.promotion == Some(PieceType::King)
            {
                if dx != 0 && dy == 0 {
                    // Straight push
                    if dx < 0 {
                        (7 + dx) as usize
                    } else {
                        (6 + dx) as usize
                    }
                } else if dx == 0 && dy != 0 {
                    // Capture sideways (shouldn't happen for pawns but handle it)
                    if dy < 0 {
                        (21 + dy) as usize
                    } else {
                        (20 + dy) as usize
                    }
                } else if dx == dy {
                    // Diagonal capture
                    if dx < 0 {
                        (35 + dx) as usize
                    } else {
                        (34 + dx) as usize
                    }
                } else if dx == -dy {
                    if dx < 0 {
                        (49 + dx) as usize
                    } else {
                        (48 + dx) as usize
                    }
                } else {
                    return None;
                }
            } else {
                // Underpromotion (Rook, Knight, Bishop)
                let up_idx = underpromotion_to_idx(m.promotion.unwrap())?;
                if dx_abs == 1 && dy == 0 {
                    64 + up_idx // Straight promotion
                } else if dx_abs == 1 && dy == -1 {
                    67 + up_idx // Capture-left promotion
                } else if dx_abs == 1 && dy == 1 {
                    70 + up_idx // Capture-right promotion
                } else {
                    return None;
                }
            }
        }
    };

    let from_index = (from_row * 8 + from_col) as usize;
    Some(((from_index * 73) + dir_idx) as u16)
}

/// Encode the board to an 8x8x16 tensor of f32 values.
/// Channel layout matches encoding.py encode_board:
///   0-5:  White pieces (R, N, B, Q, K, P)
///   6-11: Black pieces (r, n, b, q, k, p)
///   12:   Side to move (1=White, 0=Black)
///   13:   Mandatory capture indicator
///   14:   Halfmove clock normalized [0, 1]
///   15:   En-passant target square
pub fn encode_board(board: &AntichessBoard) -> [[[f32; INPUT_CHANNELS]; 8]; 8] {
    let mut encoded = [[[0.0f32; INPUT_CHANNELS]; 8]; 8];

    // Piece position channels (0-11)
    for sq in 0..64 {
        if let Some(piece) = board.piece_on(sq) {
            let row = square_row(sq);
            let col = square_col(sq);
            let channel = match (piece.piece_type, piece.color) {
                (PieceType::Rook, Color::White) => 0,
                (PieceType::Knight, Color::White) => 1,
                (PieceType::Bishop, Color::White) => 2,
                (PieceType::Queen, Color::White) => 3,
                (PieceType::King, Color::White) => 4,
                (PieceType::Pawn, Color::White) => 5,
                (PieceType::Rook, Color::Black) => 6,
                (PieceType::Knight, Color::Black) => 7,
                (PieceType::Bishop, Color::Black) => 8,
                (PieceType::Queen, Color::Black) => 9,
                (PieceType::King, Color::Black) => 10,
                (PieceType::Pawn, Color::Black) => 11,
            };
            encoded[row][col][channel] = 1.0;
        }
    }

    // Side to move
    let side_val = if matches!(board.turn, Color::White) {
        1.0
    } else {
        0.0
    };
    for row in 0..8 {
        for col in 0..8 {
            encoded[row][col][12] = side_val;
        }
    }

    // Mandatory capture indicator
    let capture_val = if board.has_legal_captures() { 1.0 } else { 0.0 };
    for row in 0..8 {
        for col in 0..8 {
            encoded[row][col][13] = capture_val;
        }
    }

    // Halfmove clock normalized
    let hmc = (board.halfmove_clock as f32 / 100.0).min(1.0);
    for row in 0..8 {
        for col in 0..8 {
            encoded[row][col][14] = hmc;
        }
    }

    // En-passant square (antichess doesn't use EP, but keep channel for compat)
    // Always 0 in antichess

    encoded
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::AntichessBoard;

    #[test]
    fn test_encode_action_e2e4() {
        let board = AntichessBoard::new();
        let m = UCIMove::from_uci("e2e4").unwrap();
        let idx = encode_action(&m, &board).unwrap();
        // e2e4: from_row=1, from_col=4, dx=2, dy=0 (southward for white pawn)
        // South dx=2 -> idx = 6 + 2 = 8
        // from_idx = (1*8+4) = 12
        // action = 12 * 73 + 8 = 876 + 8 = 884
        assert_eq!(idx as usize, (12 * 73) + 8);
    }

    #[test]
    fn test_encode_board_initial() {
        let board = AntichessBoard::new();
        let encoded = encode_board(&board);
        assert_eq!(encoded[0][0][0], 1.0); // a1 rook
        assert_eq!(encoded[7][7][6], 1.0); // h8 black rook (channel 6)
        assert_eq!(encoded[0][0][12], 1.0); // side to move = White
        assert_eq!(encoded[0][0][13], 0.0); // no captures in starting position
    }
}
