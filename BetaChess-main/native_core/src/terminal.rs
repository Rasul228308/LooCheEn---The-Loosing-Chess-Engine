//! Terminal detection — port of `AntichessBoard.outcome(claim_draw=True)` +
//! `MCTS.terminal_value`. Returns the value from the side-to-move perspective.

use crate::board::*;
use crate::movegen;

#[inline]
fn is_light(sq: u8) -> bool {
    ((sq / 8 + sq % 8) & 1) == 1
}

fn is_irreversible(mv: Move, board: &Board) -> bool {
    let ptype = piece_type(board.mailbox[mv.from as usize]);
    ptype == W_PAWN || mv.is_capture(board)
}

fn is_repetition(board: &Board, count: usize) -> bool {
    // Count occurrences of the current position within the window since the
    // last irreversible move (mirrors python-chess repetition()).
    let n = board.key_history.len();
    let current = *board.key_history.last().unwrap();
    let mut window_start = 0usize;
    // board.history_irreversible parallels key_history; index j is True when
    // the move that created position j was irreversible.
    for j in (1..n).rev() {
        if board.history_irreversible[j] {
            window_start = j;
            break;
        }
    }
    let mut cnt = 0usize;
    for &k in &board.key_history[window_start..] {
        if k == current {
            cnt += 1;
        }
    }
    cnt >= count
}

fn can_claim_threefold(board: &Board) -> bool {
    if is_repetition(board, 3) {
        return true;
    }
    // A legal move that reaches a position already seen twice.
    let n = board.key_history.len();
    let window_start = {
        let mut ws = 0usize;
        for j in (1..n).rev() {
            if board.history_irreversible[j] {
                ws = j;
                break;
            }
        }
        ws
    };
    for mv in movegen::legal_moves(board) {
        let mut child = board.clone();
        child.make_move(mv);
        let ck = child.key();
        let mut cnt = 0usize;
        for &k in &board.key_history[window_start..] {
            if k == ck {
                cnt += 1;
            }
        }
        if cnt >= 2 {
            return true;
        }
    }
    false
}

fn can_claim_fifty(board: &Board) -> bool {
    if board.halfmove >= 100 && !movegen::legal_moves(board).is_empty() {
        return true;
    }
    if board.halfmove >= 99 {
        for mv in movegen::legal_moves(board) {
            if !is_irreversible(mv, board) {
                let mut child = board.clone();
                child.make_move(mv);
                if child.halfmove >= 100 && !movegen::legal_moves(&child).is_empty() {
                    return true;
                }
            }
        }
    }
    false
}

fn has_insufficient(board: &Board, color: u8) -> bool {
    let occupied_w = board.count_pieces(WHITE);
    let occupied_b = board.count_pieces(BLACK);
    let my_occ = if color == WHITE { occupied_w } else { occupied_b };
    let their_occ = if color == WHITE { occupied_b } else { occupied_w };
    if my_occ == 0 {
        return false;
    }
    if their_occ == 0 {
        return true;
    }

    let mut bishops = 0usize;
    let mut knights = 0usize;
    let mut occupied = 0usize;
    for (sq, &p) in board.mailbox.iter().enumerate() {
        if p == 0 {
            continue;
        }
        occupied += 1;
        match piece_type(p) {
            W_BISHOP => {
                bishops += 1;
                let _ = sq;
            }
            W_KNIGHT => knights += 1,
            _ => {}
        }
    }

    if occupied == bishops {
        // All pieces are bishops.
        let mut my_light = false;
        let mut my_dark = false;
        let mut their_light = false;
        let mut their_dark = false;
        for (sq, &p) in board.mailbox.iter().enumerate() {
            if p == 0 || piece_type(p) != W_BISHOP {
                continue;
            }
            let light = is_light(sq as u8);
            let c = piece_color(p);
            if c == color {
                if light {
                    my_light = true;
                } else {
                    my_dark = true;
                }
            } else if light {
                their_light = true;
            } else {
                their_dark = true;
            }
        }
        return (my_light && !their_light) || (my_dark && !their_dark);
    }

    if occupied == knights && knights == 2 {
        let white_light = board
            .mailbox
            .iter()
            .enumerate()
            .any(|(sq, &p)| p != 0 && piece_color(p) == WHITE && is_light(sq as u8));
        let black_dark = board
            .mailbox
            .iter()
            .enumerate()
            .any(|(sq, &p)| p != 0 && piece_color(p) == BLACK && !is_light(sq as u8));
        let turn_is_color = board.turn == color;
        return (turn_is_color as u8) ^ (white_light as u8) ^ (black_dark as u8) == 1;
    }

    false
}

fn is_insufficient_material(board: &Board) -> bool {
    has_insufficient(board, WHITE) && has_insufficient(board, BLACK)
}

fn is_variant_win(board: &Board) -> bool {
    if board.side_empty(board.turn) {
        return true;
    }
    // is_stalemate (no check in antichess): not variant_end and no legal moves.
    !board.variant_end() && movegen::legal_moves(board).is_empty()
}

/// Side-to-move terminal value (None if the game is not over).
pub fn terminal_value(board: &Board) -> Option<f32> {
    // outcome(claim_draw=True), in python-chess evaluation order.
    if is_variant_win(board) {
        return Some(1.0); // winner == side to move
    }
    if is_insufficient_material(board) {
        return Some(0.0);
    }
    if movegen::legal_moves(board).is_empty() {
        return Some(0.0); // stalemate
    }
    if board.halfmove >= 150 {
        return Some(0.0); // 75-move rule
    }
    if is_repetition(board, 5) {
        return Some(0.0); // fivefold repetition
    }
    if can_claim_fifty(board) {
        return Some(0.0);
    }
    if can_claim_threefold(board) {
        return Some(0.0);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tval(fen: &str) -> Option<f32> {
        let b = Board::from_fen(fen).unwrap();
        terminal_value(&b)
    }

    #[test]
    fn startpos_not_terminal() {
        assert_eq!(tval("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1"), None);
    }

    #[test]
    fn white_king_alone_wins() {
        // python-chess MCTS test: completely empty board, white to move.
        let b = Board::from_fen("8/8/8/8/8/8/8/8 w - - 0 1").unwrap();
        assert_eq!(terminal_value(&b), Some(1.0));
    }

    #[test]
    fn black_to_move_empty_wins() {
        // MCTS test: black to move with no pieces of its own -> 1.0 (side to move).
        let b = Board::from_fen("8/8/8/8/8/8/P7/8 b - - 0 1").unwrap();
        assert_eq!(terminal_value(&b), Some(1.0));
    }

    #[test]
    fn stalemate_draw() {
        // MCTS test: white king alone vs empty -> opponent empty triggers
        // generate_legal_moves == [] -> stalemate -> 0.0.
        let b = Board::from_fen("8/8/8/8/8/8/8/K7 w - - 0 1").unwrap();
        assert_eq!(terminal_value(&b), Some(0.0));
    }
}
