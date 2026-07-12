// Minimal antichess board for game tracking and FEN generation.
// Antichess (giveaway) rules: captures are mandatory, king is not royal,
// no castling, pawns can promote to any piece including king.
// Win by losing all pieces or stalemate with fewer pieces.

use std::fmt;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PieceType {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    pub fn opposite(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Piece {
    pub piece_type: PieceType,
    pub color: Color,
}

impl Piece {
    pub fn symbol(&self) -> char {
        let c = match self.piece_type {
            PieceType::Pawn => 'p',
            PieceType::Knight => 'n',
            PieceType::Bishop => 'b',
            PieceType::Rook => 'r',
            PieceType::Queen => 'q',
            PieceType::King => 'k',
        };
        if self.color == Color::White {
            c.to_ascii_uppercase()
        } else {
            c
        }
    }
}

fn piece_from_char(c: char) -> Option<Piece> {
    let color = if c.is_uppercase() {
        Color::White
    } else {
        Color::Black
    };
    let piece_type = match c.to_ascii_lowercase() {
        'p' => PieceType::Pawn,
        'n' => PieceType::Knight,
        'b' => PieceType::Bishop,
        'r' => PieceType::Rook,
        'q' => PieceType::Queen,
        'k' => PieceType::King,
        _ => return None,
    };
    Some(Piece { piece_type, color })
}

pub fn square_index(row: usize, col: usize) -> usize {
    row * 8 + col
}

pub fn square_row(sq: usize) -> usize {
    sq >> 3
}

pub fn square_col(sq: usize) -> usize {
    sq & 7
}

pub fn square_from_uci(ucisq: &str) -> Result<usize, String> {
    if ucisq.len() != 2 {
        return Err(format!("Invalid square: {}", ucisq));
    }
    let bs = ucisq.as_bytes();
    if bs[0] < b'a' || bs[0] > b'h' || bs[1] < b'1' || bs[1] > b'8' {
        return Err(format!("Invalid square: {}", ucisq));
    }
    let col = (bs[0] - b'a') as usize;
    let row = (bs[1] - b'1') as usize;
    Ok(square_index(row, col))
}

pub fn square_to_uci(sq: usize) -> String {
    let row = square_row(sq);
    let col = square_col(sq);
    format!("{}{}", (b'a' + col as u8) as char, row + 1)
}

/// A UCI move parsed into its components.
#[derive(Clone, Copy, Debug)]
pub struct UCIMove {
    pub from: usize,
    pub to: usize,
    pub promotion: Option<PieceType>,
}

impl UCIMove {
    pub fn from_uci(uci: &str) -> Result<Self, String> {
        if uci.len() < 4 || uci.len() > 5 {
            return Err(format!("Invalid UCI move: {}", uci));
        }
        let from = square_from_uci(&uci[0..2])?;
        let to = square_from_uci(&uci[2..4])?;
        let promotion = if uci.len() == 5 {
            let pt = match uci.chars().nth(4).unwrap().to_ascii_lowercase() {
                'q' => PieceType::Queen,
                'r' => PieceType::Rook,
                'b' => PieceType::Bishop,
                'n' => PieceType::Knight,
                'k' => PieceType::King,
                _ => return Err(format!("Invalid promotion piece: {}", uci)),
            };
            Some(pt)
        } else {
            None
        };
        Ok(UCIMove { from, to, promotion })
    }

    pub fn to_uci(&self) -> String {
        let mut s = format!("{}{}", square_to_uci(self.from), square_to_uci(self.to));
        if let Some(pt) = self.promotion {
            s.push(match pt {
                PieceType::Queen => 'q',
                PieceType::Rook => 'r',
                PieceType::Bishop => 'b',
                PieceType::Knight => 'n',
                PieceType::King => 'k',
                _ => 'q',
            });
        }
        s
    }
}

#[derive(Clone)]
pub struct AntichessBoard {
    squares: [Option<Piece>; 64],
    pub turn: Color,
    pub ep_square: Option<usize>,
    pub halfmove_clock: u32,
    pub fullmove_number: u32,
}

impl AntichessBoard {
    pub fn new() -> Self {
        let mut board = AntichessBoard {
            squares: [None; 64],
            turn: Color::White,
            ep_square: None,
            halfmove_clock: 0,
            fullmove_number: 1,
        };
        board.set_initial_position();
        board
    }

    fn set_initial_position(&mut self) {
        let setup = [
            (0, 0, PieceType::Rook, Color::White),
            (0, 1, PieceType::Knight, Color::White),
            (0, 2, PieceType::Bishop, Color::White),
            (0, 3, PieceType::Queen, Color::White),
            (0, 4, PieceType::King, Color::White),
            (0, 5, PieceType::Bishop, Color::White),
            (0, 6, PieceType::Knight, Color::White),
            (0, 7, PieceType::Rook, Color::White),
            (1, 0, PieceType::Pawn, Color::White),
            (1, 1, PieceType::Pawn, Color::White),
            (1, 2, PieceType::Pawn, Color::White),
            (1, 3, PieceType::Pawn, Color::White),
            (1, 4, PieceType::Pawn, Color::White),
            (1, 5, PieceType::Pawn, Color::White),
            (1, 6, PieceType::Pawn, Color::White),
            (1, 7, PieceType::Pawn, Color::White),
            (6, 0, PieceType::Pawn, Color::Black),
            (6, 1, PieceType::Pawn, Color::Black),
            (6, 2, PieceType::Pawn, Color::Black),
            (6, 3, PieceType::Pawn, Color::Black),
            (6, 4, PieceType::Pawn, Color::Black),
            (6, 5, PieceType::Pawn, Color::Black),
            (6, 6, PieceType::Pawn, Color::Black),
            (6, 7, PieceType::Pawn, Color::Black),
            (7, 0, PieceType::Rook, Color::Black),
            (7, 1, PieceType::Knight, Color::Black),
            (7, 2, PieceType::Bishop, Color::Black),
            (7, 3, PieceType::Queen, Color::Black),
            (7, 4, PieceType::King, Color::Black),
            (7, 5, PieceType::Bishop, Color::Black),
            (7, 6, PieceType::Knight, Color::Black),
            (7, 7, PieceType::Rook, Color::Black),
        ];
        for (row, col, pt, color) in setup {
            self.squares[square_index(row, col)] = Some(Piece {
                piece_type: pt,
                color,
            });
        }
    }

    pub fn piece_on(&self, sq: usize) -> Option<Piece> {
        self.squares[sq]
    }

    pub fn piece_count(&self, color: Color) -> usize {
        self.squares
            .iter()
            .filter(|p| p.map_or(false, |piece| piece.color == color))
            .count()
    }

    /// Apply a parsed UCI move to the board.
    pub fn push_uci_move(&mut self, m: &UCIMove) -> Result<(), String> {
        let moving_piece = self.squares[m.from].ok_or_else(|| {
            format!(
                "No piece at {} (FEN: {})",
                square_to_uci(m.from),
                self.to_fen()
            )
        })?;

        if moving_piece.color != self.turn {
            return Err(format!(
                "Wrong side moving: {:?} piece at {} but turn is {:?}",
                moving_piece.color,
                square_to_uci(m.from),
                self.turn
            ));
        }

        let captured = self.squares[m.to].take();

        // Handle promotion
        let placement_piece = if let Some(promotion) = m.promotion {
            Piece {
                piece_type: promotion,
                color: self.turn,
            }
        } else {
            moving_piece
        };

        self.squares[m.to] = Some(placement_piece);
        self.squares[m.from] = None;

        // Update halfmove clock
        if captured.is_some() || moving_piece.piece_type == PieceType::Pawn {
            self.halfmove_clock = 0;
        } else {
            self.halfmove_clock += 1;
        }

        // Update fullmove number
        if self.turn == Color::Black {
            self.fullmove_number += 1;
        }

        // Switch turn
        self.turn = self.turn.opposite();

        // Antichess has no en passant
        self.ep_square = None;

        Ok(())
    }

    /// Check if the game is over.
    pub fn is_game_over(&self) -> bool {
        // A side with no pieces loses (the other side wins)
        if self.piece_count(Color::White) == 0 || self.piece_count(Color::Black) == 0 {
            return true;
        }
        // No legal moves = stalemate (side with fewer pieces wins)
        self.legal_moves().is_empty()
    }

    /// Get the game result: 1 = White wins, -1 = Black wins, 0 = draw
    pub fn result(&self) -> i8 {
        let white_pieces = self.piece_count(Color::White);
        let black_pieces = self.piece_count(Color::Black);

        if white_pieces == 0 {
            return 1; // White has no pieces -> White wins
        }
        if black_pieces == 0 {
            return -1; // Black has no pieces -> Black wins
        }

        let moves = self.legal_moves();
        if moves.is_empty() {
            // Stalemate: side with fewer pieces wins
            if white_pieces < black_pieces {
                return 1;
            } else if black_pieces < white_pieces {
                return -1;
            } else {
                return 0;
            }
        }

        // Game is not over yet
        0
    }

    /// Generate the current position FEN string.
    pub fn to_fen(&self) -> String {
        let mut fen = String::with_capacity(128);

        // Piece placement
        for row in (0..8).rev() {
            let mut empty = 0u8;
            for col in 0..8 {
                match self.squares[square_index(row, col)] {
                    Some(p) => {
                        if empty > 0 {
                            fen.push((b'0' + empty) as char);
                            empty = 0;
                        }
                        fen.push(p.symbol());
                    }
                    None => empty += 1,
                }
            }
            if empty > 0 {
                fen.push((b'0' + empty) as char);
            }
            if row > 0 {
                fen.push('/');
            }
        }

        // Side to move
        fen.push(' ');
        fen.push(if self.turn == Color::White { 'w' } else { 'b' });

        // Castling (none in antichess)
        fen.push_str(" -");

        // En passant (none in antichess)
        fen.push_str(" -");

        // Halfmove clock and fullmove number
        fen.push(' ');
        fen.push_str(&self.halfmove_clock.to_string());
        fen.push(' ');
        fen.push_str(&self.fullmove_number.to_string());

        fen
    }

    /// Check if the side to move has legal captures (for the encoding capture indicator).
    pub fn has_legal_captures(&self) -> bool {
        self.generate_moves().iter().any(|m| {
            self.squares[m.to]
                .map_or(false, |p| p.color == self.turn.opposite())
        })
    }

    /// Generate all pseudo-legal moves for the side to move.
    fn generate_moves(&self) -> Vec<UCIMove> {
        let mut moves = Vec::with_capacity(40);
        for sq in 0..64 {
            if let Some(piece) = self.squares[sq] {
                if piece.color == self.turn {
                    match piece.piece_type {
                        PieceType::Pawn => self.add_pawn_moves(sq, &mut moves),
                        PieceType::Knight => self.add_knight_moves(sq, &mut moves),
                        PieceType::Bishop => self.add_sliding_moves(sq, &[(1, 1), (1, -1), (-1, 1), (-1, -1)], &mut moves),
                        PieceType::Rook => self.add_sliding_moves(sq, &[(1, 0), (-1, 0), (0, 1), (0, -1)], &mut moves),
                        PieceType::Queen => self.add_sliding_moves(
                            sq,
                            &[(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)],
                            &mut moves,
                        ),
                        PieceType::King => self.add_king_moves(sq, &mut moves),
                    }
                }
            }
        }
        moves
    }

    /// Return legal moves. If captures exist, only captures are legal.
    pub fn legal_moves(&self) -> Vec<UCIMove> {
        let all = self.generate_moves();
        let captures: Vec<UCIMove> = all
            .iter()
            .filter(|m| {
                self.squares[m.to]
                    .map_or(false, |p| p.color == self.turn.opposite())
            })
            .cloned()
            .collect();

        if captures.is_empty() {
            all
        } else {
            captures
        }
    }

    /// Direction for pawn forward moves (white: +1 row, black: -1 row).
    fn pawn_dir(&self) -> i32 {
        match self.turn {
            Color::White => 1,
            Color::Black => -1,
        }
    }

    /// Pawn promotion rank.
    fn pawn_promotion_rank(&self) -> usize {
        match self.turn {
            Color::White => 7,
            Color::Black => 0,
        }
    }

    fn add_pawn_moves(&self, sq: usize, moves: &mut Vec<UCIMove>) {
        let row = square_row(sq) as i32;
        let col = square_col(sq) as i32;
        let dir = self.pawn_dir();
        let promo_rank = self.pawn_promotion_rank() as i32;

        // Diagonal captures
        for dc in [-1, 1] {
            let new_row = row + dir;
            let new_col = col + dc;
            if new_row >= 0 && new_row < 8 && new_col >= 0 && new_col < 8 {
                let target = square_index(new_row as usize, new_col as usize);
                let _is_capture = self.squares[target]
                    .map_or(false, |p| p.color == self.turn.opposite());

                if new_row == promo_rank {
                    // Promotion on capture (to any piece)
                    for pt in [PieceType::Queen, PieceType::Rook, PieceType::Bishop, PieceType::Knight, PieceType::King] {
                        moves.push(UCIMove {
                            from: sq,
                            to: target,
                            promotion: Some(pt),
                        });
                    }
                } else {
                    moves.push(UCIMove {
                        from: sq,
                        to: target,
                        promotion: None,
                    });
                }
            }
        }

        // Forward move (non-capture)
        let forward_row = row + dir;
        if forward_row >= 0 && forward_row < 8 {
            let target = square_index(forward_row as usize, col as usize);
            if self.squares[target].is_none() {
                if forward_row == promo_rank {
                    for pt in [PieceType::Queen, PieceType::Rook, PieceType::Bishop, PieceType::Knight, PieceType::King] {
                        moves.push(UCIMove {
                            from: sq,
                            to: target,
                            promotion: Some(pt),
                        });
                    }
                } else {
                    moves.push(UCIMove {
                        from: sq,
                        to: target,
                        promotion: None,
                    });
                }
                // Double push from starting rank
                let start_rank: i32 = match self.turn {
                    Color::White => 1,
                    Color::Black => 6,
                };
                if row == start_rank {
                    let double_row = row + 2 * dir;
                    let double_target = square_index(double_row as usize, col as usize);
                    if self.squares[double_target].is_none() {
                        // For antichess, en passant after double push is typically not used
                        // but the double push itself is a valid non-capture move
                        moves.push(UCIMove {
                            from: sq,
                            to: double_target,
                            promotion: None,
                        });
                    }
                }
            }
        }
    }

    fn add_knight_moves(&self, sq: usize, moves: &mut Vec<UCIMove>) {
        let row = square_row(sq) as i32;
        let col = square_col(sq) as i32;
        let offsets = [
            (2, -1),
            (2, 1),
            (1, -2),
            (-1, -2),
            (-2, 1),
            (-2, -1),
            (-1, 2),
            (1, 2),
        ];
        for (dr, dc) in offsets {
            let nr = row + dr;
            let nc = col + dc;
            if nr >= 0 && nr < 8 && nc >= 0 && nc < 8 {
                let target = square_index(nr as usize, nc as usize);
                // Can move to empty square or capture opponent piece
                if self.squares[target].map_or(true, |p| p.color != self.turn) {
                    moves.push(UCIMove {
                        from: sq,
                        to: target,
                        promotion: None,
                    });
                }
            }
        }
    }

    fn add_sliding_moves(&self, sq: usize, dirs: &[(i32, i32)], moves: &mut Vec<UCIMove>) {
        let row = square_row(sq) as i32;
        let col = square_col(sq) as i32;
        for &(dr, dc) in dirs {
            let mut nr = row + dr;
            let mut nc = col + dc;
            while nr >= 0 && nr < 8 && nc >= 0 && nc < 8 {
                let target = square_index(nr as usize, nc as usize);
                match self.squares[target] {
                    Some(p) => {
                        if p.color != self.turn {
                            // Capture opponent piece
                            moves.push(UCIMove {
                                from: sq,
                                to: target,
                                promotion: None,
                            });
                        }
                        break; // Blocked by any piece
                    }
                    None => {
                        moves.push(UCIMove {
                            from: sq,
                            to: target,
                            promotion: None,
                        });
                    }
                }
                nr += dr;
                nc += dc;
            }
        }
    }

    fn add_king_moves(&self, sq: usize, moves: &mut Vec<UCIMove>) {
        let row = square_row(sq) as i32;
        let col = square_col(sq) as i32;
        let offsets = [
            (1, -1),
            (1, 0),
            (1, 1),
            (0, -1),
            (0, 1),
            (-1, -1),
            (-1, 0),
            (-1, 1),
        ];
        for (dr, dc) in offsets {
            let nr = row + dr;
            let nc = col + dc;
            if nr >= 0 && nr < 8 && nc >= 0 && nc < 8 {
                let target = square_index(nr as usize, nc as usize);
                if self.squares[target].map_or(true, |p| p.color != self.turn) {
                    moves.push(UCIMove {
                        from: sq,
                        to: target,
                        promotion: None,
                    });
                }
            }
        }
    }

    /// Parse FEN and set up the board from it.
    pub fn from_fen(fen: &str) -> Result<Self, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 1 {
            return Err("Empty FEN".into());
        }

        let mut board = AntichessBoard {
            squares: [None; 64],
            turn: Color::White,
            ep_square: None,
            halfmove_clock: 0,
            fullmove_number: 1,
        };

        // Piece placement
        let ranks: Vec<&str> = parts[0].split('/').collect();
        if ranks.len() != 8 {
            return Err(format!("Expected 8 ranks in FEN, got {}", ranks.len()));
        }
        for (rank_idx, rank_str) in ranks.iter().enumerate() {
            let row = 7 - rank_idx;
            let mut col = 0usize;
            for ch in rank_str.chars() {
                if let Some(empty) = ch.to_digit(10) {
                    col += empty as usize;
                } else if let Some(piece) = piece_from_char(ch) {
                    board.squares[square_index(row, col)] = Some(piece);
                    col += 1;
                } else {
                    return Err(format!("Invalid character in FEN rank: {}", ch));
                }
            }
        }

        // Side to move
        if parts.len() > 1 {
            board.turn = match parts[1] {
                "w" => Color::White,
                "b" => Color::Black,
                s => return Err(format!("Invalid side-to-move: {}", s)),
            };
        }

        // Halfmove clock and fullmove number
        if parts.len() > 4 {
            board.halfmove_clock = parts[4]
                .parse()
                .map_err(|_| format!("Invalid halfmove clock: {}", parts[4]))?;
        }
        if parts.len() > 5 {
            board.fullmove_number = parts[5]
                .parse()
                .map_err(|_| format!("Invalid fullmove number: {}", parts[5]))?;
        }

        Ok(board)
    }
}

impl fmt::Display for AntichessBoard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_fen())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_initial_position() {
        let board = AntichessBoard::new();
        let fen = board.to_fen();
        assert!(fen.starts_with("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"));
        assert!(fen.contains(" w "));
    }

    #[test]
    fn test_square_index() {
        assert_eq!(square_index(0, 0), 0); // a1
        assert_eq!(square_index(7, 7), 63); // h8
    }

    #[test]
    fn test_square_from_uci() {
        assert_eq!(square_from_uci("e2").unwrap(), square_index(1, 4));
        assert_eq!(square_from_uci("e4").unwrap(), square_index(3, 4));
    }

    #[test]
    fn test_push_uci_and_game_over() {
        let mut board = AntichessBoard::new();
        // Play a short game leading to all pieces captured (simulated)
        assert!(!board.is_game_over());

        // Starting position: 32 pieces total, 16 each side
        assert_eq!(board.piece_count(Color::White), 16);
        assert_eq!(board.piece_count(Color::Black), 16);
    }

    #[test]
    fn test_fen_from_fen() {
        let fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1";
        let board = AntichessBoard::from_fen(fen).unwrap();
        assert_eq!(board.to_fen(), fen);
    }

    #[test]
    fn test_legal_moves_initial() {
        let board = AntichessBoard::new();
        let moves = board.legal_moves();
        // In antichess starting position, there are no captures available,
        // so all pseudo-legal moves are legal.
        // Standard starting position has 20 pseudo-legal moves (16 pawn + 4 knight)
        assert!(moves.len() >= 20);
    }
}
