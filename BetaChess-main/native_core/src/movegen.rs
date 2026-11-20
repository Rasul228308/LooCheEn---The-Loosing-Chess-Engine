//! Antichess legal move generation + 8x8x73 action-index encoding.
//!
//! Move generation mirrors `AntichessBoard.generate_legal_moves`:
//! pseudo-legal moves with captures mandatory (if any capture exists, only
//! captures are legal). No king-safety filtering, no castling.

use crate::board::*;

// promotion piece types (1..=6): K=6, Q=5, R=4, B=3, N=2
pub const PROMO_KNIGHT: u8 = 2;
pub const PROMO_BISHOP: u8 = 3;
pub const PROMO_ROOK: u8 = 4;
pub const PROMO_QUEEN: u8 = 5;
pub const PROMO_KING: u8 = 6;
// Move-generation order for promotions (python-chess yields the king variant
// of a queen promotion first): K, Q, R, B, N.
pub const ALL_PROMOTIONS: [u8; 5] = [PROMO_KING, PROMO_QUEEN, PROMO_ROOK, PROMO_BISHOP, PROMO_KNIGHT];

const KNIGHT_OFFSETS: [(i32, i32); 8] = [
    (2, -1),
    (2, 1),
    (1, -2),
    (-1, -2),
    (-2, 1),
    (-2, -1),
    (-1, 2),
    (1, 2),
];

const KING_OFFSETS: [(i32, i32); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
];

const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

#[inline]
fn in_bounds(row: i32, col: i32) -> bool {
    (0..8).contains(&row) && (0..8).contains(&col)
}

/// Sliding targets from a square, sorted descending by target square
/// (matches python-chess `scan_reversed` ordering).
fn sliding_targets(board: &Board, from: u8, dirs: &[(i32, i32)]) -> Vec<u8> {
    let row = from / 8;
    let col = from % 8;
    let mut targets: Vec<u8> = Vec::with_capacity(8);
    for &(dr, dc) in dirs {
        let mut r = row as i32 + dr;
        let mut c = col as i32 + dc;
        while in_bounds(r, c) {
            let to = (r * 8 + c) as u8;
            targets.push(to);
            if board.mailbox[to as usize] != 0 {
                break;
            }
            r += dr;
            c += dc;
        }
    }
    targets.sort_by(|a, b| b.cmp(a));
    targets
}

/// Legal moves in python-chess order: non-pawns (descending), pawn captures,
/// then (quiet branch) single/double pushes; ep captures last in the capture
/// branch. Mirrors `AntichessBoard.generate_legal_moves`.
pub fn legal_moves(board: &Board) -> Vec<Move> {
    if board.variant_end() {
        return Vec::new();
    }
    let us = board.turn;
    let enemy = us ^ 1;

    // Capture branch.
    let mut captures: Vec<Move> = Vec::with_capacity(32);
    for from in (0..64u8).rev() {
        let code = board.mailbox[from as usize];
        if code == 0 || piece_color(code) != us || piece_type(code) == W_PAWN {
            continue;
        }
        let targets = match piece_type(code) {
            W_KNIGHT => knight_targets(board, from, us),
            W_BISHOP => sliding_targets(board, from, &BISHOP_DIRS),
            W_ROOK => sliding_targets(board, from, &ROOK_DIRS),
            W_QUEEN => {
                let mut t = sliding_targets(board, from, &ROOK_DIRS);
                t.extend(sliding_targets(board, from, &BISHOP_DIRS));
                t.sort_by(|a, b| b.cmp(a));
                t
            }
            W_KING => king_targets(board, from, us),
            _ => unreachable!(),
        };
        for to in targets {
            let target = board.mailbox[to as usize];
            if target != 0 && piece_color(target) == enemy {
                captures.push(Move { from, to, promo: 0 });
            }
        }
    }
    // Pawn captures (descending pawn squares, descending targets).
    for from in (0..64u8).rev() {
        let code = board.mailbox[from as usize];
        if code == 0 || piece_color(code) != us || piece_type(code) != W_PAWN {
            continue;
        }
        pawn_captures(board, from, us, enemy, &mut captures);
    }
    // En passant captures (capturers descending).
    if let Some(ep) = board.ep {
        let ep_row = ep / 8;
        let ep_col = ep % 8;
        let capturer_row = if us == WHITE { ep_row as i32 - 1 } else { ep_row as i32 + 1 };
        for dc in [-1i32, 1] {
            let c = ep_col as i32 + dc;
            if !(0..8).contains(&c) {
                continue;
            }
            let from = (capturer_row * 8 + c) as u8;
            let p = board.mailbox[from as usize];
            if p != 0 && piece_color(p) == us && piece_type(p) == W_PAWN {
                captures.push(Move { from, to: ep, promo: 0 });
            }
        }
    }
    if !captures.is_empty() {
        return captures;
    }

    // Quiet branch: non-pawns, then single pushes, then double pushes.
    let mut quiet: Vec<Move> = Vec::with_capacity(32);
    for from in (0..64u8).rev() {
        let code = board.mailbox[from as usize];
        if code == 0 || piece_color(code) != us || piece_type(code) == W_PAWN {
            continue;
        }
        let targets = match piece_type(code) {
            W_KNIGHT => knight_targets(board, from, us),
            W_BISHOP => sliding_targets(board, from, &BISHOP_DIRS),
            W_ROOK => sliding_targets(board, from, &ROOK_DIRS),
            W_QUEEN => {
                let mut t = sliding_targets(board, from, &ROOK_DIRS);
                t.extend(sliding_targets(board, from, &BISHOP_DIRS));
                t.sort_by(|a, b| b.cmp(a));
                t
            }
            W_KING => king_targets(board, from, us),
            _ => unreachable!(),
        };
        for to in targets {
            if board.mailbox[to as usize] == 0 {
                quiet.push(Move { from, to, promo: 0 });
            }
        }
    }
    pawn_pushes(board, us, &mut quiet);
    quiet
}

fn knight_targets(board: &Board, from: u8, us: u8) -> Vec<u8> {
    let row = from / 8;
    let col = from % 8;
    let mut targets: Vec<u8> = Vec::with_capacity(8);
    for &(dr, dc) in &KNIGHT_OFFSETS {
        let r = row as i32 + dr;
        let c = col as i32 + dc;
        if !in_bounds(r, c) {
            continue;
        }
        let to = (r * 8 + c) as u8;
        if board.mailbox[to as usize] == 0 || piece_color(board.mailbox[to as usize]) != us {
            targets.push(to);
        }
    }
    targets.sort_by(|a, b| b.cmp(a));
    targets
}

fn king_targets(board: &Board, from: u8, us: u8) -> Vec<u8> {
    let row = from / 8;
    let col = from % 8;
    let mut targets: Vec<u8> = Vec::with_capacity(8);
    for &(dr, dc) in &KING_OFFSETS {
        let r = row as i32 + dr;
        let c = col as i32 + dc;
        if !in_bounds(r, c) {
            continue;
        }
        let to = (r * 8 + c) as u8;
        if board.mailbox[to as usize] == 0 || piece_color(board.mailbox[to as usize]) != us {
            targets.push(to);
        }
    }
    targets.sort_by(|a, b| b.cmp(a));
    targets
}

fn pawn_captures(board: &Board, from: u8, us: u8, enemy: u8, out: &mut Vec<Move>) {
    let row = from / 8;
    let col = from % 8;
    let dir: i32 = if us == WHITE { 1 } else { -1 };
    let promo_rank: i32 = if us == WHITE { 7 } else { 0 };
    let to_row = row as i32 + dir;
    if !in_bounds(to_row, col as i32) {
        return;
    }
    let promo = to_row == promo_rank;
    let mut targets: Vec<u8> = Vec::with_capacity(2);
    for dc in [-1i32, 1] {
        let c = col as i32 + dc;
        if !in_bounds(to_row, c) {
            continue;
        }
        let to = (to_row * 8 + c) as u8;
        let target = board.mailbox[to as usize];
        if target != 0 && piece_color(target) == enemy {
            targets.push(to);
        }
    }
    targets.sort_by(|a, b| b.cmp(a));
    for to in targets {
        if promo {
            for &p in &ALL_PROMOTIONS {
                out.push(Move { from, to, promo: p });
            }
        } else {
            out.push(Move { from, to, promo: 0 });
        }
    }
}

fn pawn_pushes(board: &Board, us: u8, out: &mut Vec<Move>) {
    let dir: i32 = if us == WHITE { 1 } else { -1 };
    let promo_rank: i32 = if us == WHITE { 7 } else { 0 };
    let start_rank: i32 = if us == WHITE { 1 } else { 6 };
    let mut single: Vec<u8> = Vec::new();
    let mut double: Vec<u8> = Vec::new();
    for from in (0..64u8).rev() {
        let code = board.mailbox[from as usize];
        if code == 0 || piece_color(code) != us || piece_type(code) != W_PAWN {
            continue;
        }
        let row = from / 8;
        let col = from % 8;
        let to_row = row as i32 + dir;
        if !in_bounds(to_row, col as i32) {
            continue;
        }
        let to = (to_row * 8 + col as i32) as u8;
        if board.mailbox[to as usize] == 0 {
            single.push(to);
            if row as i32 == start_rank {
                let to2 = (to_row + dir) * 8 + col as i32;
                if board.mailbox[to2 as usize] == 0 {
                    double.push(to2 as u8);
                }
            }
        }
    }
    single.sort_by(|a, b| b.cmp(a));
    double.sort_by(|a, b| b.cmp(a));
    for to in single {
        let from = if us == WHITE { to - 8 } else { to + 8 };
        if to / 8 == promo_rank as u8 {
            for &p in &ALL_PROMOTIONS {
                out.push(Move { from, to, promo: p });
            }
        } else {
            out.push(Move { from, to, promo: 0 });
        }
    }
    for to in double {
        let from = if us == WHITE { to - 16 } else { to + 16 };
        out.push(Move { from, to, promo: 0 });
    }
}

/// Legal moves encoded as 8x8x73 action indices (python-chess order).
pub fn legal_action_indices(board: &Board) -> Vec<i32> {
    legal_moves(board)
        .into_iter()
        .map(|m| encode_action(m, board))
        .collect()
}

// ---------------------------------------------------------------------------
// Action index encoding (port of encoding.py)
// ---------------------------------------------------------------------------

// Knight (dx,dy) -> direction index.
const KNIGHT_DXDY_TO_IDX: [(i32, i32); 8] = [
    (2, -1),
    (2, 1),
    (1, -2),
    (-1, -2),
    (-2, 1),
    (-2, -1),
    (-1, 2),
    (1, 2),
];

/// Encode (from, to, promo, piece_type) into [0, 4672).
pub fn encode_move_parts(from: u8, to: u8, promo: u8, ptype: u8) -> i32 {
    let from_row = from / 8;
    let from_col = from % 8;
    let to_row = to / 8;
    let to_col = to % 8;
    let dx = to_row as i32 - from_row as i32;
    let dy = to_col as i32 - from_col as i32;
    let idx: i32;

    let is_slider_like = matches!(
        ptype,
        W_ROOK | W_BISHOP | W_QUEEN | W_KING
    ) || (matches!(ptype, W_PAWN) && matches!(promo, 0 | W_QUEEN));

    if is_slider_like {
        if dx != 0 && dy == 0 {
            idx = if dx < 0 { 7 + dx } else { 6 + dx };
        } else if dx == 0 && dy != 0 {
            idx = if dy < 0 { 21 + dy } else { 20 + dy };
        } else if dx == dy {
            idx = if dx < 0 { 35 + dx } else { 34 + dx };
        } else if dx == -dy {
            idx = if dx < 0 { 49 + dx } else { 48 + dx };
        } else {
            // A pawn that is not a knight and not reaching a promotion rank
            // should always hit one of the above; be defensive and clamp.
            idx = 0;
        }
    } else if ptype == W_KNIGHT {
        let mut found = 0usize;
        for (i, &(kdx, kdy)) in KNIGHT_DXDY_TO_IDX.iter().enumerate() {
            if kdx == dx && kdy == dy {
                found = i;
                break;
            }
        }
        idx = 56 + found as i32;
    } else if ptype == W_PAWN && promo == PROMO_KING {
        // King promotion has no dedicated plane. Reuse pawn-irrelevant
        // knight planes 56..58 for straight / capture-left / capture-right.
        idx = 56 + if dx.abs() == 1 && dy == 0 {
            0
        } else if dx.abs() == 1 && dy == -1 {
            1
        } else {
            2
        };
    } else {
        // Pawn underpromotion (R/N/B) reaching the last rank.
        let under = match promo {
            W_ROOK => 0,
            W_KNIGHT => 1,
            W_BISHOP => 2,
            _ => 0,
        };
        if dx.abs() == 1 && dy == 0 {
            idx = 64 + under;
        } else if dx.abs() == 1 && dy == -1 {
            idx = 67 + under;
        } else {
            idx = 70 + under;
        }
    }

    let from_square_index = from_row as i32 * 8 + from_col as i32;
    from_square_index * 73 + idx
}

/// Encode a generated move against the current board.
pub fn encode_action(mv: Move, board: &Board) -> i32 {
    let ptype = piece_type(board.mailbox[mv.from as usize]);
    encode_move_parts(mv.from, mv.to, mv.promo, ptype)
}

// ---------------------------------------------------------------------------
// Action index decode (port of encoding.py decode_action)
// ---------------------------------------------------------------------------

const KNIGHT_IDX_TO_DXDY: [(i32, i32); 8] = [
    (2, -1),
    (2, 1),
    (1, -2),
    (-1, -2),
    (-2, 1),
    (-2, -1),
    (-1, 2),
    (1, 2),
];

/// Decode an action index into a Move against a board state. `ptype` is the
/// piece type on the from square.
pub fn decode_action(encoded: i32, board: &Board) -> Move {
    let from_square_index = encoded / 73;
    let idx = encoded % 73;
    let from_row = from_square_index / 8;
    let from_col = from_square_index % 8;
    let from = (from_row * 8 + from_col) as u8;

    let ptype = piece_type(board.mailbox[from as usize]);

    let (dx, dy): (i32, i32);
    let mut promo: u8 = 0;

    if ptype == W_PAWN && (56..59).contains(&idx) {
        dx = if board.turn == WHITE { 1 } else { -1 };
        dy = [0, -1, 1][(idx - 56) as usize];
        promo = PROMO_KING;
    } else if idx < 7 {
        dx = idx - 7;
        dy = 0;
    } else if idx < 14 {
        dx = idx - 6;
        dy = 0;
    } else if idx < 21 {
        dx = 0;
        dy = idx - 21;
    } else if idx < 28 {
        dx = 0;
        dy = idx - 20;
    } else if idx < 35 {
        dx = idx - 35;
        dy = dx;
    } else if idx < 42 {
        dx = idx - 34;
        dy = dx;
    } else if idx < 49 {
        dx = idx - 49;
        dy = -dx;
    } else if idx < 56 {
        dx = idx - 48;
        dy = -dx;
    } else if idx < 64 {
        let (kdx, kdy) = KNIGHT_IDX_TO_DXDY[(idx - 56) as usize];
        dx = kdx;
        dy = kdy;
    } else {
        let dir: i32 = if board.turn == WHITE { 1 } else { -1 };
        let dy_of = [0, -1, 1][(((idx - 64) / 3) % 3) as usize];
        dx = dir;
        dy = dy_of;
        promo = match (idx - 64) % 3 {
            0 => W_ROOK,
            1 => W_KNIGHT,
            2 => W_BISHOP,
            _ => unreachable!(),
        };
    }

    let to_row = from_row + dx;
    let to_col = from_col + dy;
    let to = (to_row * 8 + to_col) as u8;
    if ptype == W_PAWN && promo == 0 && (to_row == 0 || to_row == 7) {
        promo = W_QUEEN;
    }
    Move { from, to, promo }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn actions(fen: &str) -> Vec<i32> {
        let b = Board::from_fen(fen).unwrap();
        let mut v = legal_action_indices(&b);
        v.sort();
        v
    }

    #[test]
    fn startpos_20_moves() {
        let b = Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1").unwrap();
        assert_eq!(legal_moves(&b).len(), 20);
    }

    #[test]
    fn white_pawn_promo_actions() {
        // e7e8 -> Q 3803, K 3852, R 3860, N 3861, B 3862.
        assert_eq!(
            actions("8/4P3/8/8/8/8/8/4k3 w - - 0 1"),
            vec![3803, 3852, 3860, 3861, 3862]
        );
    }

    #[test]
    fn mandatory_capture_only() {
        // Probe: d2e3 is the only legal move (captures the rook on e3).
        assert_eq!(actions("8/8/8/8/8/4r3/3P4/4k3 w - - 0 1"), vec![838]);
    }

    #[test]
    fn en_passant_capture() {
        // Probe: e5d6 is the only move (ep capture, mandatory).
        assert_eq!(actions("8/8/8/3pP3/8/8/8/4k3 w - d6 0 1"), vec![2677]);
    }

    #[test]
    fn king_moves_encoded() {
        // Probe for K a1: a1a2=7, a1b1=21, a1b2=35.
        let mut expect = vec![7, 21, 35];
        expect.sort();
        assert_eq!(actions("8/8/8/8/8/8/8/K6k w - - 0 1"), expect);
    }

    #[test]
    fn black_pawn_pushes() {
        // Probe: black e7 -> e7e6=3802, e7e5=3801.
        let mut expect = vec![3801, 3802];
        let mut all = actions("4k3/4p3/8/8/8/8/8/4K3 b - - 0 1");
        all.retain(|&a| a == 3801 || a == 3802);
        expect.sort();
        all.sort();
        assert_eq!(all, expect);
    }

    #[test]
    fn decode_roundtrip() {
        let b = Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1").unwrap();
        for mv in legal_moves(&b) {
            let enc = encode_action(mv, &b);
            let dec = decode_action(enc, &b);
            assert_eq!(mv.from, dec.from);
            assert_eq!(mv.to, dec.to);
            assert_eq!(dec.promo, mv.promo, "promotion must round-trip exactly");
            assert_eq!(encode_action(dec, &b), enc);
        }
    }

    #[test]
    fn capture_promotions_all_five() {
        // Probe: e7xf8 yields K/Q/R/B/N.
        let b = Board::from_fen("5r2/4P3/8/8/8/8/8/4k3 w - - 0 1").unwrap();
        let moves = legal_moves(&b);
        let f8 = (56 + 5) as u8;
        let caps: Vec<Move> = moves
            .iter()
            .filter(|m| m.to == f8)
            .copied()
            .collect();
        assert_eq!(caps.len(), 5);
    }
}
