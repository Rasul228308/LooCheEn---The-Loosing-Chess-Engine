mod board;
mod encode;
mod movegen;
mod search;
mod terminal;
mod tt;

use numpy::{IntoPyArray, PyArray1, PyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use board::Board;
use search::Search;
use search::SearchParams;

/// Parse a FEN and return the sorted legal action indices as a numpy int32 array.
#[pyfunction]
fn legal_action_indices<'py>(fen: &str, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let board = Board::from_fen(fen).map_err(|e| PyValueError::new_err(e))?;
    let mut actions = movegen::legal_action_indices(&board);
    actions.sort();
    Ok(actions.into_pyarray(py))
}

/// Encode a board (FEN) to a (16, 8, 8) float32 numpy array.
#[pyfunction]
fn encode_board<'py>(fen: &str, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let board = Board::from_fen(fen).map_err(|e| PyValueError::new_err(e))?;
    let mut data = vec![0f32; encode::INPUT_CHANNELS * 8 * 8];
    encode::encode_board(&board, &mut data);
    let arr = PyArray3::from_vec3(py, &reshape(&data)).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr)
}

/// Side-to-move terminal value for a FEN, or None if not terminal.
#[pyfunction]
fn terminal_value(fen: &str) -> PyResult<Option<f32>> {
    let board = Board::from_fen(fen).map_err(|e| PyValueError::new_err(e))?;
    Ok(terminal::terminal_value(&board))
}

/// Cache evaluation key for a FEN (halfmove clock + raw en passant folded in).
#[pyfunction]
fn eval_key(fen: &str) -> PyResult<u64> {
    let board = Board::from_fen(fen).map_err(|e| PyValueError::new_err(e))?;
    Ok(board.eval_key())
}

fn board_to_fen(board: &Board) -> String {
    const PIECES: [char; 16] = [
        '.', 'P', 'N', 'B', 'R', 'Q', 'K', '.', '.', 'p', 'n', 'b', 'r', 'q', 'k', '.',
    ];
    let mut out = String::new();
    for rank in (0..8).rev() {
        let mut empty = 0;
        for file in 0..8 {
            let piece = board.mailbox[rank * 8 + file];
            if piece == 0 {
                empty += 1;
            } else {
                if empty > 0 {
                    out.push(char::from(b'0' + empty));
                    empty = 0;
                }
                out.push(PIECES[piece as usize]);
            }
        }
        if empty > 0 {
            out.push(char::from(b'0' + empty));
        }
        if rank > 0 {
            out.push('/');
        }
    }
    out.push(' ');
    out.push(if board.turn == board::WHITE { 'w' } else { 'b' });
    out.push_str(" - ");
    match board.ep {
        Some(sq) => {
            out.push(char::from(b'a' + (sq % 8)));
            out.push(char::from(b'1' + (sq / 8)));
        }
        None => out.push('-'),
    }
    out.push_str(&format!(" {} {}", board.halfmove, board.fullmove));
    out
}

/// Forced-chain probe: apply the unique legal move until one of >=2 legal
/// moves, a terminal position, or 64 steps. Returns
/// (steps, end_fen, terminal_result) with terminal_result from the side to
/// move at the end position.
#[pyfunction]
fn forced_chain_probe(fen: &str) -> PyResult<(usize, String, Option<f32>)> {
    let mut board = Board::from_fen(fen).map_err(|e| PyValueError::new_err(e))?;
    let mut steps = 0usize;
    loop {
        if let Some(value) = terminal::terminal_value(&board) {
            return Ok((steps, board_to_fen(&board), Some(value)));
        }
        let actions = movegen::legal_action_indices(&board);
        if actions.len() != 1 || steps >= 64 {
            return Ok((steps, board_to_fen(&board), None));
        }
        let mv = movegen::decode_action(actions[0], &board);
        board.make_move(mv);
        steps += 1;
    }
}

/// Replay UCI moves from a start FEN and return the terminal value (used by
/// the differential tests to validate make_move + history tracking).
#[pyfunction]
fn replay_terminal_value(fen: &str, moves: Vec<String>) -> PyResult<Option<f32>> {
    let mut board = Board::from_fen(fen).map_err(|e| PyValueError::new_err(e))?;
    for s in moves {
        board
            .push_uci(&s)
            .map_err(|e| PyValueError::new_err(format!("move {s}: {e}")))?;
    }
    Ok(terminal::terminal_value(&board))
}

/// Replay UCI moves from a start FEN and encode the resulting board. Used by
/// the differential tests to validate make_move (ep, clocks) + encoding.
#[pyfunction]
fn replay_encode<'py>(
    fen: &str,
    moves: Vec<String>,
    py: Python<'py>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let mut board = Board::from_fen(fen).map_err(|e| PyValueError::new_err(e))?;
    for s in moves {
        board
            .push_uci(&s)
            .map_err(|e| PyValueError::new_err(format!("move {s}: {e}")))?;
    }
    let mut data = vec![0f32; encode::INPUT_CHANNELS * 8 * 8];
    encode::encode_board(&board, &mut data);
    let arr = PyArray3::from_vec3(py, &reshape(&data)).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr)
}

/// Convert a flat (16*8*8) vec into a Vec<Vec<Vec<f32>>> for numpy.
fn reshape(flat: &[f32]) -> Vec<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(16);
    for c in 0..16 {
        let mut plane = Vec::with_capacity(8);
        for r in 0..8 {
            let mut row = Vec::with_capacity(8);
            for f in 0..8 {
                row.push(flat[c * 64 + r * 8 + f]);
            }
            plane.push(row);
        }
        out.push(plane);
    }
    out
}

/// The native UCT search object. One instance per self-play worker (persists
/// the tree across moves for subtree reuse). The NN is a Python callback that
/// receives a flat (B,16,8,8) batch and returns (priors, q).
#[pyclass]
struct UctSearch {
    params: SearchParams,
    infer: Py<PyAny>,
    search: Option<Search>,
    seed: u64,
}

#[pymethods]
impl UctSearch {
    #[new]
    fn new(params: &Bound<'_, PyAny>, infer: Py<PyAny>, seed: u64) -> PyResult<Self> {
        let p = SearchParams::from_dict(params)?;
        Ok(UctSearch {
            params: p,
            infer,
            search: None,
            seed,
        })
    }

    /// Run a search. `fen` is the start FEN and `moves` the move history up to
    /// the current position (used to rebuild the root when the tree was not
    /// retained). Returns (best_action, policy, q, root_visits, timings).
    #[pyo3(signature = (fen, moves, num_reads, add_root_noise))]
    fn search<'py>(
        &mut self,
        py: Python<'py>,
        fen: &str,
        moves: Vec<String>,
        num_reads: usize,
        add_root_noise: bool,
    ) -> PyResult<(i32, Bound<'py, PyArray1<f32>>, f32, f32, Bound<'py, PyDict>)> {
        let mut search = match self.search.take() {
            Some(s) if s.root_matches(fen, &moves) => s,
            Some(mut s) => {
                s.set_position(fen, &moves)
                    .map_err(|e| PyValueError::new_err(e))?;
                s
            }
            None => {
                let mut s = Search::new(self.params.clone(), self.infer.clone_ref(py), self.seed);
                s.set_position(fen, &moves)
                    .map_err(|e| PyValueError::new_err(e))?;
                s
            }
        };

        let out = search.run(py, num_reads, add_root_noise)?;
        let policy = out.policy.clone().into_pyarray(py);
        let timings = PyDict::new(py);
        for (name, secs) in &out.timings {
            if name == "inference_count" || name == "tt_hits" || name == "tt_policy_hits" {
                // Count, not a millisecond accumulator.
                timings.set_item(name, *secs)?;
            } else {
                timings.set_item(name, secs / 1000.0)?;
            }
        }
        // Non-timing provenance keys in the same dict: the result status
        // ("searched" | "search_skipped_forced_root" | "terminal_root") and the
        // actual number of select-leaf simulations performed. Consumers that
        // only read numeric timings must skip these keys (native_search does).
        timings.set_item("status", out.status.clone())?;
        timings.set_item("simulations", out.simulations as f64)?;
        let best = out.best_action;
        let q = out.q;
        let rv = out.root_visits;
        self.search = Some(search);
        Ok((best, policy, q, rv, timings))
    }

    /// Subtree reuse after a move is played.
    fn advance(&mut self, action: i32, reuse_prob: f64) {
        if let Some(s) = self.search.as_mut() {
            s.advance(action, reuse_prob as f32);
        }
    }

    /// Accepted subtree-reuse promotions since this UctSearch was created.
    /// Read-only diagnostic counter; increments only when ``advance`` promotes
    /// an explored child to the new root.
    fn reuse_count(&self) -> u64 {
        self.search.as_ref().map(|s| s.reuse_count()).unwrap_or(0)
    }

    /// Root node slot arrays (action_idxes, priors, visits) as numpy arrays,
    /// for a UCTNode-compatible read surface.
    fn root_stats<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<f32>>)> {
        let (actions, priors, visits) = match self.search.as_ref() {
            Some(s) => s.root_stats(),
            None => (Vec::new(), Vec::new(), Vec::new()),
        };
        Ok((
            actions.into_pyarray(py),
            priors.into_pyarray(py),
            visits.into_pyarray(py),
        ))
    }

    /// Root node per-slot child Q values (side-to-move perspective), aligned
    /// with the arrays from ``root_stats``. Unvisited slots are 0.0.
    fn root_child_qs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let qs = match self.search.as_ref() {
            Some(s) => s.root_child_qs(),
            None => Vec::new(),
        };
        Ok(qs.into_pyarray(py))
    }

    /// Search flag values (defaults: both false).
    fn forced_chain_flag(&self) -> bool {
        self.params.forced_chain
    }
    fn mcts_solver_flag(&self) -> bool {
        self.params.mcts_solver
    }
    fn max_forced_chain_value(&self) -> usize {
        self.params.max_forced_chain
    }
    /// Forced-root shortcuts taken on the last run.
    fn forced_root_shortcuts(&self) -> u64 {
        self.search.as_ref().map(|s| s.forced_root_shortcuts()).unwrap_or(0)
    }
    /// Select-leaf simulations performed on a reused root subtree on the last run.
    fn reads_on_reused_root(&self) -> u64 {
        self.search.as_ref().map(|s| s.reads_on_reused_root()).unwrap_or(0)
    }
    /// Total forced-chain steps walked on the last run.
    fn forced_chain_steps(&self) -> u64 {
        self.search.as_ref().map(|s| s.forced_chain_steps()).unwrap_or(0)
    }
    /// Nodes proven a win for the side to move on the last run (mcts_solver).
    fn proven_wins(&self) -> u64 {
        self.search.as_ref().map(|s| s.proven_wins()).unwrap_or(0)
    }
    /// Nodes proven a loss for the side to move on the last run (mcts_solver).
    fn proven_losses(&self) -> u64 {
        self.search.as_ref().map(|s| s.proven_losses()).unwrap_or(0)
    }
    /// Root node's proven value from the side to move (mcts_solver).
    fn root_proven(&self) -> Option<f32> {
        self.search.as_ref().and_then(|s| s.root_proven())
    }
    /// Finite root value estimate (side to move) on the last run.
    fn root_value(&self) -> f32 {
        self.search.as_ref().map(|s| s.root_value()).unwrap_or(f32::NAN)
    }
}

#[pymodule]
fn betachess_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(legal_action_indices, m)?)?;
    m.add_function(wrap_pyfunction!(encode_board, m)?)?;
    m.add_function(wrap_pyfunction!(terminal_value, m)?)?;
    m.add_function(wrap_pyfunction!(eval_key, m)?)?;
    m.add_function(wrap_pyfunction!(forced_chain_probe, m)?)?;
    m.add_function(wrap_pyfunction!(replay_terminal_value, m)?)?;
    m.add_function(wrap_pyfunction!(replay_encode, m)?)?;
    m.add_class::<UctSearch>()?;
    Ok(())
}
