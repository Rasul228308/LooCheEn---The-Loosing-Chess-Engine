//! Compact Antichess board: mailbox representation, FEN parsing, move make/unmake.
//!
//! Matches `chess.variant.AntichessBoard` (python-chess 1.11) semantics:
//! - pawns move in the standard direction (white toward rank 8, black toward rank 1)
//! - promotions to K/Q/R/B/N (K duplicates Q for encoding purposes)
//! - mandatory captures, en passant, no castling, no checks/king safety
//! - game ends when either side has no pieces (`is_variant_end`) or by the standard
//!   draw rules (stalemate, insufficient material, 50-move, repetition).

pub const WHITE: u8 = 0;
pub const BLACK: u8 = 1;

// Piece codes: 0 = empty; white 1..=6 (P N B R Q K); black 9..=14.
pub const EMPTY: u8 = 0;
pub const W_PAWN: u8 = 1;
pub const W_KNIGHT: u8 = 2;
pub const W_BISHOP: u8 = 3;
pub const W_ROOK: u8 = 4;
pub const W_QUEEN: u8 = 5;
pub const W_KING: u8 = 6;
pub const B_PAWN: u8 = 9;
pub const B_KNIGHT: u8 = 10;
pub const B_BISHOP: u8 = 11;
pub const B_ROOK: u8 = 12;
pub const B_QUEEN: u8 = 13;
pub const B_KING: u8 = 14;

// Piece type (1..=6) extracted from a piece code; 0 if empty.
#[inline]
pub fn piece_type(code: u8) -> u8 {
    if code == 0 {
        0
    } else if code <= 6 {
        code
    } else {
        code - 8
    }
}

#[inline]
pub fn piece_color(code: u8) -> u8 {
    if code == 0 {
        2
    } else if code <= 6 {
        WHITE
    } else {
        BLACK
    }
}

// A generated move. promo uses piece types 1..=6 (2=knight,3=bishop,4=rook,5=queen,6=king).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Move {
    pub from: u8,
    pub to: u8,
    pub promo: u8,
}

impl Move {
    #[inline]
    pub fn is_capture(&self, board: &Board) -> bool {
        let target = board.mailbox[self.to as usize];
        if target != 0 {
            return true;
        }
        // En passant capture: a pawn moving to the ep square.
        board.ep == Some(self.to) && (piece_type(board.mailbox[self.from as usize]) == W_PAWN || piece_type(board.mailbox[self.from as usize]) == B_PAWN)
    }
}

#[derive(Clone)]
pub struct Board {
    pub mailbox: [u8; 64],
    pub turn: u8,
    pub halfmove: u32,
    pub fullmove: u32,
    pub ep: Option<u8>,
    // Full position history (transposition keys), game start -> current, for
    // repetition detection. Includes the current position at the end.
    pub key_history: Vec<u64>,
    // Parallel to key_history: entry j is True when the move that created
    // position j was irreversible (pawn move or capture). Index 0 is the
    // initial position and is always False.
    pub history_irreversible: Vec<bool>,
}

impl Board {
    pub fn empty() -> Self {
        Board {
            mailbox: [EMPTY; 64],
            turn: WHITE,
            halfmove: 0,
            fullmove: 1,
            ep: None,
            key_history: Vec::new(),
            history_irreversible: Vec::new(),
        }
    }

    pub fn from_fen(fen: &str) -> Result<Board, String> {
        let mut board = Board::empty();
        let mut parts = fen.split_whitespace();
        let placement = parts.next().ok_or("empty FEN")?;
        let mut sq = 56usize; // a8
        for ch in placement.chars() {
            match ch {
                '/' => {
                    if sq % 8 != 0 {
                        return Err(format!("bad FEN rank: {fen}"));
                    }
                    sq -= 16;
                }
                '1'..='8' => {
                    sq += (ch as u8 - b'0') as usize;
                }
                'p' => {
                    board.mailbox[sq] = B_PAWN;
                    sq += 1;
                }
                'n' => {
                    board.mailbox[sq] = B_KNIGHT;
                    sq += 1;
                }
                'b' => {
                    board.mailbox[sq] = B_BISHOP;
                    sq += 1;
                }
                'r' => {
                    board.mailbox[sq] = B_ROOK;
                    sq += 1;
                }
                'q' => {
                    board.mailbox[sq] = B_QUEEN;
                    sq += 1;
                }
                'k' => {
                    board.mailbox[sq] = B_KING;
                    sq += 1;
                }
                'P' => {
                    board.mailbox[sq] = W_PAWN;
                    sq += 1;
                }
                'N' => {
                    board.mailbox[sq] = W_KNIGHT;
                    sq += 1;
                }
                'B' => {
                    board.mailbox[sq] = W_BISHOP;
                    sq += 1;
                }
                'R' => {
                    board.mailbox[sq] = W_ROOK;
                    sq += 1;
                }
                'Q' => {
                    board.mailbox[sq] = W_QUEEN;
                    sq += 1;
                }
                'K' => {
                    board.mailbox[sq] = W_KING;
                    sq += 1;
                }
                c => return Err(format!("bad FEN char {c}")),
            }
        }

        if let Some(tok) = parts.next() {
            board.turn = if tok == "w" { WHITE } else { BLACK };
        }
        // castling rights are irrelevant in Antichess (python-chess clears them)
        let _ = parts.next();
        if let Some(tok) = parts.next() {
            if tok != "-" {
                let bytes = tok.as_bytes();
                if bytes.len() == 2 {
                    let file = (bytes[0] as char).to_ascii_lowercase() as i32 - 'a' as i32;
                    let rank = bytes[1] as char as i32 - '1' as i32;
                    if (0..8).contains(&file) && (0..8).contains(&rank) {
                        board.ep = Some((rank * 8 + file) as u8);
                    }
                }
            }
        }
        if let Some(tok) = parts.next() {
            if let Ok(n) = tok.parse() {
                board.halfmove = n;
            }
        }
        if let Some(tok) = parts.next() {
            if let Ok(n) = tok.parse() {
                board.fullmove = n;
            }
        }
        board.key_history.push(board.key());
        board.history_irreversible.push(false);
        Ok(board)
    }

    #[inline]
    pub fn count_pieces(&self, color: u8) -> usize {
        self.mailbox
            .iter()
            .filter(|&&p| p != 0 && piece_color(p) == color)
            .count()
    }

    /// No pieces of this color at all.
    #[inline]
    pub fn side_empty(&self, color: u8) -> bool {
        self.count_pieces(color) == 0
    }

    /// Antichess variant end: either side has no pieces left.
    #[inline]
    pub fn variant_end(&self) -> bool {
        self.side_empty(WHITE) || self.side_empty(BLACK)
    }

    /// True when the en passant target is capturable by a legal pawn move.
    /// Mirrors python-chess `has_legal_en_passant()`.
    #[inline]
    pub fn has_legal_ep(&self) -> bool {
        let Some(ep) = self.ep else {
            return false;
        };
        let row = ep / 8;
        let col = ep % 8;
        let capturer_row = if self.turn == WHITE {
            row as i32 - 1
        } else {
            row as i32 + 1
        };
        if !(0..8).contains(&capturer_row) {
            return false;
        }
        for dc in [-1i32, 1] {
            let c = col as i32 + dc;
            if !(0..8).contains(&c) {
                continue;
            }
            let sq = (capturer_row * 8 + c) as usize;
            let p = self.mailbox[sq];
            if p != 0 && piece_color(p) == self.turn && piece_type(p) == W_PAWN {
                return true;
            }
        }
        false
    }

    /// Repetition/history key: piece placement, side to move, and ep file.
    /// Halfmove/fullmove clocks are intentionally excluded (python-chess parity).
    /// The ep file counts only when a legal en passant capture exists.
    /// Used for `key_history` and repetition detection only.
    #[inline]
    pub fn key(&self) -> u64 {
        let mut k = 0u64;
        for (sq, &p) in self.mailbox.iter().enumerate() {
            if p != 0 {
                k ^= zobrist_piece(p, sq as u8);
            }
        }
        if self.turn == WHITE {
            k ^= ZOBRIST_TURN;
        }
        if self.has_legal_ep() {
            let ep = self.ep.unwrap();
            k ^= ZOBRIST_EP[ep as usize % 8];
        }
        k
    }

    /// Evaluation/TT key: repetition key XOR a deterministic hash of the
    /// halfmove clock, XOR the raw en-passant square contribution. The encoder
    /// consumes halfmove (plane 14) and terminal detection depends on it (50-move,
    /// 75-move rules), and consumes the *raw* en-passant state (plane 15), so
    /// positions must not share a TT entry unless both the clock and the raw ep
    /// state match. ``key()`` keeps repetition identity (legal-en-passant-only);
    /// the raw field is a distinct contribution and cannot cancel the legal-ep
    /// term folded into ``key()``.
    #[inline]
    pub fn eval_key(&self) -> u64 {
        self.key() ^ zobrist_halfmove(self.halfmove) ^ zobrist_ep_raw(self.ep)
    }

    /// Apply a move, pushing the new position onto the key history.
    pub fn make_move(&mut self, mv: Move) {
        let from = mv.from as usize;
        let to = mv.to as usize;
        let piece = self.mailbox[from];
        let captured = self.mailbox[to];
        let moving = piece_type(piece);
        let irreversible = moving == W_PAWN || captured != EMPTY;

        self.mailbox[from] = EMPTY;
        self.mailbox[to] = if mv.promo != 0 {
            match mv.promo {
                2 => if piece_color(piece) == WHITE { W_KNIGHT } else { B_KNIGHT },
                3 => if piece_color(piece) == WHITE { W_BISHOP } else { B_BISHOP },
                4 => if piece_color(piece) == WHITE { W_ROOK } else { B_ROOK },
                5 => if piece_color(piece) == WHITE { W_QUEEN } else { B_QUEEN },
                6 => if piece_color(piece) == WHITE { W_KING } else { B_KING },
                _ => piece,
            }
        } else {
            piece
        };

        // En passant capture: remove the pawn behind the ep square.
        if captured == EMPTY && self.ep == Some(to as u8) && (moving == W_PAWN || moving == B_PAWN) {
            let cap_sq = if self.turn == WHITE { to as i32 - 8 } else { to as i32 + 8 };
            self.mailbox[cap_sq as usize] = EMPTY;
        }

        // Set the new ep target from a double pawn push.
        self.ep = None;
        if moving == W_PAWN || moving == B_PAWN {
            let from_rank = from / 8;
            let to_rank = to / 8;
            if (from_rank as i32 - to_rank as i32).abs() == 2 {
                let ep_target = ((from_rank + to_rank) / 2 * 8 + to % 8) as u8;
                // EP target is only "on" if a capture would actually be possible,
                // matching python-chess's ep_square semantics. We mirror the
                // python-chess behavior of setting the square unconditionally on
                // the push; legality of the ep capture is checked at movegen time
                // via an attack test, so the square is always recorded.
                self.ep = Some(ep_target);
            }
        }

        if moving == W_PAWN || moving == B_PAWN || captured != EMPTY {
            self.halfmove = 0;
        } else {
            self.halfmove += 1;
        }
        if self.turn == BLACK {
            self.fullmove += 1;
        }
        self.turn ^= 1;
        self.key_history.push(self.key());
        self.history_irreversible.push(irreversible);
    }
}

// ---------------------------------------------------------------------------
// Zobrist tables (deterministic, generated at first use)
// ---------------------------------------------------------------------------

use std::sync::OnceLock;

pub static ZOBRIST_PIECE: OnceLock<[[u64; 64]; 15]> = OnceLock::new();
pub static ZOBRIST_TURN: u64 = 0x9e37_79b9_7f4a_7c15;
pub static ZOBRIST_EP: [u64; 8] = [
    0x61c8_8646_855d_e7e2,
    0xa5aa_dc1f_8a8e_5f50,
    0xf3c0_81a1_2f5d_2b10,
    0xc2e1_8f3b_4d7a_6c89,
    0x9b62_7a45_31ed_8f04,
    0x7d3c_5f90_2bea_6d31,
    0x40ab_cd27_19f8_e546,
    0x6e28_93d4_50cf_1ab7,
];

fn zobrist_piece(code: u8, sq: u8) -> u64 {
    let table = ZOBRIST_PIECE.get_or_init(|| {
        let mut t = [[0u64; 64]; 15];
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for row in t.iter_mut() {
            for cell in row.iter_mut() {
                // xorshift64*
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *cell = seed;
            }
        }
        t
    });
    table[code as usize][sq as usize]
}

/// Deterministic hash of the halfmove clock for the eval/TT key.
/// Uses a splitmix64 finalizer so any u32 value maps to a well-distributed u64.
#[inline]
fn zobrist_halfmove(halfmove: u32) -> u64 {
    let mut x = halfmove as u64;
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    x
}

/// Deterministic raw en-passant contribution to the eval/TT key (0 when there
/// is no raw en-passant target). Uses the same splitmix64 finalizer style as
/// `zobrist_halfmove`, seeded from the square, so the raw state has an explicit,
/// collision-resistant field contribution that cannot cancel the legal-en-passant
/// Zobrist term folded into `key()`.
#[inline]
fn zobrist_ep_raw(ep: Option<u8>) -> u64 {
    match ep {
        None => 0,
        Some(ep) => {
            let mut x = ep as u64 + 0x9e37_79b9_7f4a_7c15;
            x ^= x >> 30;
            x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x ^= x >> 27;
            x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^= x >> 31;
            x
        }
    }
}

// ---------------------------------------------------------------------------
// FEN serialization (for debugging/tests)
// ---------------------------------------------------------------------------

impl Board {
    /// Parse a UCI move string ("e2e4", "e7e8q", "e7f8k").
    pub fn parse_uci(&self, s: &str) -> Result<Move, String> {
        let b = s.as_bytes();
        if b.len() < 4 {
            return Err(format!("bad uci: {s}"));
        }
        let from_file = (b[0] as char).to_ascii_lowercase() as i32 - 'a' as i32;
        let from_rank = (b[1] as char) as i32 - '1' as i32;
        let to_file = (b[2] as char).to_ascii_lowercase() as i32 - 'a' as i32;
        let to_rank = (b[3] as char) as i32 - '1' as i32;
        if !(0..8).contains(&from_file)
            || !(0..8).contains(&from_rank)
            || !(0..8).contains(&to_file)
            || !(0..8).contains(&to_rank)
        {
            return Err(format!("bad uci: {s}"));
        }
        let from = (from_rank * 8 + from_file) as u8;
        let to = (to_rank * 8 + to_file) as u8;
        let promo = if b.len() >= 5 {
            match (b[4] as char).to_ascii_lowercase() {
                'q' => W_QUEEN,
                'k' => W_KING,
                'r' => W_ROOK,
                'b' => W_BISHOP,
                'n' => W_KNIGHT,
                _ => 0,
            }
        } else {
            0
        };
        Ok(Move { from, to, promo })
    }

    /// Parse and apply a UCI move.
    pub fn push_uci(&mut self, s: &str) -> Result<(), String> {
        let mv = self.parse_uci(s)?;
        self.make_move(mv);
        Ok(())
    }
}

impl std::fmt::Display for Board {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let chars = [
            '.', 'P', 'N', 'B', 'R', 'Q', 'K', '.', '.', 'p', 'n', 'b', 'r', 'q', 'k',
        ];
        for rank in (0..8).rev() {
            let mut empties = 0;
            for file in 0..8 {
                let sq = (rank * 8 + file) as usize;
                let p = self.mailbox[sq];
                if p == 0 {
                    empties += 1;
                } else {
                    if empties > 0 {
                        write!(f, "{empties}")?;
                        empties = 0;
                    }
                    write!(f, "{}", chars[p as usize])?;
                }
            }
            if empties > 0 {
                write!(f, "{empties}")?;
            }
            if rank > 0 {
                write!(f, "/")?;
            }
        }
        write!(
            f,
            " {} {} {} {}",
            if self.turn == WHITE { "w" } else { "b" },
            "-",
            match self.ep {
                Some(ep) => format!(
                    "{}{}",
                    (b'a' + (ep % 8)) as char,
                    (b'1' + ep / 8) as char
                ),
                None => "-".to_string(),
            },
            self.fullmove
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fen_roundtrip_startpos() {
        let b = Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1").unwrap();
        assert_eq!(b.count_pieces(WHITE), 16);
        assert_eq!(b.count_pieces(BLACK), 16);
        assert_eq!(b.turn, WHITE);
        assert_eq!(b.fullmove, 1);
        assert_eq!(format!("{b}"), "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 1");
    }

    #[test]
    fn white_pawn_e2_pushes() {
        let mut b = Board::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
        // e2->e3 and e2->e4 should both be generated by movegen.
        let moves = crate::movegen::legal_moves(&b);
        let e2 = (8 + 4) as u8;
        let e3 = (16 + 4) as u8;
        let e4 = (24 + 4) as u8;
        assert!(moves.contains(&Move { from: e2, to: e3, promo: 0 }));
        assert!(moves.contains(&Move { from: e2, to: e4, promo: 0 }));
        b.make_move(Move { from: e2, to: e4, promo: 0 });
        assert_eq!(b.ep, Some((16 + 4) as u8));
    }

    #[test]
    fn white_pawn_promotions() {
        let b = Board::from_fen("8/4P3/8/8/8/8/8/4k3 w - - 0 1").unwrap();
        let moves = crate::movegen::legal_moves(&b);
        let e7 = (48 + 4) as u8;
        let e8 = (56 + 4) as u8;
        let mut promos: Vec<u8> = moves
            .iter()
            .filter(|m| m.from == e7 && m.to == e8)
            .map(|m| m.promo)
            .collect();
        promos.sort();
        // Q, K, R, B, N promotions (king duplicated with queen in python-chess).
        assert_eq!(promos, vec![2, 3, 4, 5, 6]);
    }

    #[test]
    fn eval_key_cross_clock_miss() {
        let b0 = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let b99 = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 99 1").unwrap();
        let b100 = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 100 1").unwrap();
        assert_ne!(b0.eval_key(), b99.eval_key());
        assert_ne!(b0.eval_key(), b100.eval_key());
        assert_ne!(b99.eval_key(), b100.eval_key());
    }

    #[test]
    fn eval_key_same_clock_hit() {
        let b1 = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 5 1").unwrap();
        let b2 = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 5 1").unwrap();
        assert_eq!(b1.eval_key(), b2.eval_key());
    }

    #[test]
    fn eval_key_repetition_key_unchanged() {
        let b0 = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let b50 = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 50 1").unwrap();
        let b100 = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 100 1").unwrap();
        assert_eq!(b0.key(), b50.key());
        assert_eq!(b0.key(), b100.key());
    }

    #[test]
    fn eval_key_clock_boundaries() {
        let cases = [
            ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", 0u32),
            ("4k3/8/8/8/8/8/8/4K3 w - - 99 1", 99),
            ("4k3/8/8/8/8/8/8/4K3 w - - 100 1", 100),
            ("4k3/8/8/8/8/8/8/4K3 w - - 149 1", 149),
            ("4k3/8/8/8/8/8/8/4K3 w - - 150 1", 150),
            ("4k3/8/8/8/8/8/8/4K3 w - - 999 1", 999),
        ];
        let mut keys = std::collections::HashSet::new();
        for (fen, _) in &cases {
            let b = Board::from_fen(fen).unwrap();
            keys.insert(b.eval_key());
        }
        assert_eq!(keys.len(), cases.len(), "all clock boundaries must produce distinct eval keys");
    }

    #[test]
    fn eval_key_move_changes_key() {
        let start = Board::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
        let mut moved = start.clone();
        moved.make_move(Move { from: 12, to: 28, promo: 0 });
        assert_ne!(start.eval_key(), moved.eval_key());
        assert_ne!(start.key(), moved.key());
    }

    #[test]
    fn eval_key_halfmove_resets_on_pawn() {
        let mut b = Board::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 50 1").unwrap();
        let before = b.eval_key();
        b.make_move(Move { from: 12, to: 28, promo: 0 });
        assert_eq!(b.halfmove, 0);
        assert_ne!(b.eval_key(), before);
    }

    #[test]
    fn eval_key_large_halfmove() {
        let b = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 4294967295 1").unwrap();
        let _ = b.eval_key();
        let b2 = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 4294967294 1").unwrap();
        assert_ne!(b.eval_key(), b2.eval_key());
    }

    #[test]
    fn tt_clock_separation_before_after() {
        use crate::tt::TranspositionTable;
        let b0 = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let b100 = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 100 1").unwrap();

        // BEFORE (pre-fix, TT keyed by key()): store at halfmove 0, probe at
        // halfmove 100 — the stale cross-clock HIT this fix eliminates.
        let mut before = TranspositionTable::new(16);
        before.store_q_only(b0.key(), 0.42, 3);
        let before_cross_hit = before.probe(b100.key()).is_some();
        let before_same_hit = before.probe(b0.key()).is_some();

        // AFTER (TT keyed by eval_key()): identical store, cross-clock probe.
        let mut after = TranspositionTable::new(16);
        after.store_q_only(b0.eval_key(), 0.42, 3);
        let after_cross_hit = after.probe(b100.eval_key()).is_some();
        let after_same_hit = after.probe(b0.eval_key()).is_some();

        assert!(before_cross_hit, "pre-fix behavior: key() collides across clocks");
        assert!(before_same_hit, "pre-fix same-clock reuse worked");
        assert!(!after_cross_hit, "eval_key must miss across different clocks");
        assert!(after_same_hit, "same-clock reuse must be preserved");

        // Measured counter table: before = 2 probes/2 hits (1 wrong);
        // after = 2 probes/1 hit (0 wrong).
        assert_eq!((before.probes, before.hits_q), (2, 2));
        assert_eq!((after.probes, after.hits_q), (2, 1));
    }

    #[test]
    fn eval_key_distinguishes_raw_en_passant_state() {
        // Same placement / turn / halfmove clock -> equal repetition key, but a
        // different raw en-passant state (double push with no legal capture ->
        // raw ep d6 vs single push -> ep None). The encoder's plane 15 differs,
        // so eval keys must differ; repetition identity stays unchanged.
        let q = Board::from_fen("4k3/8/8/3p4/4P3/8/8/4K3 w - d6 0 2").unwrap();
        let p = Board::from_fen("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 3").unwrap();

        assert_eq!(q.key(), p.key(), "repetition identity must ignore raw ep");
        assert_eq!(q.turn, p.turn);
        assert_eq!(q.halfmove, p.halfmove);
        assert_ne!(q.eval_key(), p.eval_key(), "raw ep must distinguish eval keys");
    }

    #[test]
    fn raw_en_passant_pair_reached_by_legal_native_moves() {
        // 1. e4 d5 leaves the raw ep target on d6 even though no legal en
        // passant capture exists (the white pawn is on e4, not e5). The same
        // placement/turn/clock written without the raw ep field must keep the
        // repetition key and change the eval key (encoder plane 15 differs).
        let mut board =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1").unwrap();
        board.push_uci("e2e4").unwrap();
        board.push_uci("d7d5").unwrap();
        assert_eq!(board.ep, Some(43), "d7d5 must record the raw ep target d6");
        assert!(!board.has_legal_ep(), "e4 cannot capture en passant on d6");

        let twin =
            Board::from_fen("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w - - 0 2").unwrap();
        assert_eq!(board.key(), twin.key(), "repetition identity must ignore raw ep");
        assert_eq!(board.halfmove, twin.halfmove);
        assert_ne!(board.eval_key(), twin.eval_key(), "raw ep must change the eval key");
    }

    #[test]
    fn eval_key_identical_state_still_matches() {
        // Identical state -> equal repetition key and equal eval key (same-state
        // TT hit preserved).
        let a = Board::from_fen("4k3/8/8/3p4/4P3/8/8/4K3 w - d6 0 2").unwrap();
        let b = Board::from_fen("4k3/8/8/3p4/4P3/8/8/4K3 w - d6 0 2").unwrap();
        assert_eq!(a.key(), b.key());
        assert_eq!(a.eval_key(), b.eval_key());
    }
}
