//! 16-plane board encoding — port of `encoding.encode_board` in the
//! transposed (16, 8, 8) layout the network consumes: plane[channel][rank][file].

use crate::board::*;
use crate::movegen;

pub const INPUT_CHANNELS: usize = 16;
pub const MOVE_REPRESENTATION_SIZE: usize = 8 * 8 * 73;

/// Piece type -> plane offset. NOTE: encoding.py's dict order is
/// R,N,B,Q,K,P (white 0..5, black 6..11) even though the docstring claims
/// P,N,B,R,Q,K — the network was trained on the dict order, so we match it.
#[inline]
fn piece_plane(ptype: u8, color: u8) -> usize {
    (match ptype {
        W_ROOK => 0,
        W_KNIGHT => 1,
        W_BISHOP => 2,
        W_QUEEN => 3,
        W_KING => 4,
        W_PAWN => 5,
        _ => unreachable!(),
    }) + if color == WHITE { 0 } else { 6 }
}

/// Encode into a caller-provided `[16 * 8 * 8]` buffer (C-order, channel-major).
pub fn encode_board(board: &Board, out: &mut [f32]) {
    debug_assert_eq!(out.len(), INPUT_CHANNELS * 8 * 8);
    for v in out.iter_mut() {
        *v = 0.0;
    }

    for (sq, &p) in board.mailbox.iter().enumerate() {
        if p == 0 {
            continue;
        }
        let rank = sq / 8;
        let file = sq % 8;
        let plane = piece_plane(piece_type(p), piece_color(p));
        out[plane * 64 + rank * 8 + file] = 1.0;
    }

    let turn_plane = 12;
    for rank in 0..8 {
        for file in 0..8 {
            out[turn_plane * 64 + rank * 8 + file] = if board.turn == WHITE { 1.0 } else { 0.0 };
        }
    }

    // Mandatory-capture indicator (plane 13).
    let has_capture = movegen::legal_moves(board)
        .iter()
        .any(|m| m.is_capture(board));
    let capture_plane = 13;
    for rank in 0..8 {
        for file in 0..8 {
            out[capture_plane * 64 + rank * 8 + file] = if has_capture { 1.0 } else { 0.0 };
        }
    }

    // Halfmove clock, normalized (plane 14).
    let hm = (board.halfmove as f32 / 100.0).min(1.0);
    let hm_plane = 14;
    for rank in 0..8 {
        for file in 0..8 {
            out[hm_plane * 64 + rank * 8 + file] = hm;
        }
    }

    // En passant target square (plane 15).
    if let Some(ep) = board.ep {
        let rank = ep / 8;
        let file = ep % 8;
        out[15 * 64 + (rank as usize) * 8 + (file as usize)] = 1.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startpos_planes() {
        let b = Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1").unwrap();
        let mut out = vec![0f32; 16 * 64];
        encode_board(&b, &mut out);
        // 8 white pawns on rank 2 (plane 5, rank index 1).
        let plane5 = &out[5 * 64..6 * 64];
        for file in 0..8 {
            assert_eq!(plane5[1 * 8 + file], 1.0);
        }
        // 8 black pawns on rank 7 (plane 11, rank index 6).
        let plane11 = &out[11 * 64..12 * 64];
        for file in 0..8 {
            assert_eq!(plane11[6 * 8 + file], 1.0);
        }
        // turn plane all 1 for white.
        for rank in 0..8 {
            for file in 0..8 {
                assert_eq!(out[12 * 64 + rank * 8 + file], 1.0);
            }
        }
        // no ep, mandatory-capture plane: startpos has no captures.
        for rank in 0..8 {
            for file in 0..8 {
                assert_eq!(out[13 * 64 + rank * 8 + file], 0.0);
            }
        }
    }
}
