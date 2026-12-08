//! Native UCT search — a direct port of MCTS.py's batched search loop
//! (UCT_search_with_batching + UCTNode/select_leaf/expand/backup semantics).
//!
//! Rust owns the tree (arena of SearchNode) and the transposition table; the
//! only Python dependency is the batched NN inference callback, called once per
//! leaf batch.

use std::collections::HashMap;
use std::time::Instant;

use pyo3::prelude::*;
use pyo3::types::PyTuple;
use numpy::PyArrayMethods;

use crate::board::*;
use crate::movegen;
use crate::terminal;
use crate::tt::TranspositionTable;

pub const MOVE_REPRESENTATION_SIZE: usize = 8 * 8 * 73;

// ---------------------------------------------------------------------------
// Params
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct SearchParams {
    pub c_puct: f32,
    pub fpu_reduction: f32,
    pub virtual_loss: f32,
    pub dirichlet_alpha: f32,
    pub dirichlet_epsilon: f32,
    pub inference_batch_size: usize,
    pub enable_batching: bool,
    #[allow(dead_code)]
    pub tt_capacity: usize,
    pub add_root_noise: bool,
    /// Forced-root fast path (OQ-search-1): when true, a NONTERMINAL root with
    /// exactly one legal move is structurally expanded and the simulation
    /// budget is clamped to a single simulation (evaluate the sole child,
    /// back it up, one-hot policy). Default false — callers that need a
    /// deeply-searched root value keep the normal budget unless they opt in
    /// via ``mcts.forced_root_fast_path``.
    pub forced_root_fast_path: bool,
    /// Forced-chain extension: nodes with exactly one legal move are walked
    /// without an NN eval until a terminal (exact backed-up value) or a
    /// branching node is reached. Default off.
    pub forced_chain: bool,
    /// Maximum number of forced-chain steps before an NN eval is forced.
    /// Prevents infinite loops on repeating forced moves. Default 64.
    pub max_forced_chain: usize,
    /// MCTS-solver: prove win/loss on nodes and propagate upwards. Default off.
    pub mcts_solver: bool,
    #[allow(dead_code)]
    pub search_mode: String,
    #[allow(dead_code)]
    pub subtree_reuse: f32,
    #[allow(dead_code)]
    pub num_reads: usize,
    #[allow(dead_code)]
    pub seed: u64,
}

impl SearchParams {
    pub fn from_dict(d: &Bound<'_, PyAny>) -> PyResult<SearchParams> {
        let get = |k: &str, default: f32| -> PyResult<f32> {
            if let Ok(v) = d.get_item(k) {
                if !v.is_none() {
                    return v.extract::<f64>().map(|x| x as f32);
                }
            }
            Ok(default)
        };
        let get_usize = |k: &str, default: usize| -> PyResult<usize> {
            if let Ok(v) = d.get_item(k) {
                if !v.is_none() {
                    return v.extract::<usize>();
                }
            }
            Ok(default)
        };
        let get_bool = |k: &str, default: bool| -> PyResult<bool> {
            if let Ok(v) = d.get_item(k) {
                if !v.is_none() {
                    return v.extract::<bool>();
                }
            }
            Ok(default)
        };
        let get_str = |k: &str, default: &str| -> PyResult<String> {
            if let Ok(v) = d.get_item(k) {
                if !v.is_none() {
                    return v.extract::<String>();
                }
            }
            Ok(default.to_string())
        };
        Ok(SearchParams {
            c_puct: get("c_puct", 1.5)?,
            fpu_reduction: get("fpu_reduction", 0.2)?,
            virtual_loss: get("virtual_loss", 1.0)?,
            dirichlet_alpha: get("dirichlet_alpha", 0.3)?,
            dirichlet_epsilon: get("dirichlet_epsilon", 0.25)?,
            inference_batch_size: get_usize("inference_batch_size", 64)?,
            enable_batching: get_bool("enable_batching", true)?,
            tt_capacity: get_usize("tt_capacity", 100_000)?,
            add_root_noise: get_bool("add_root_noise", true)?,
            forced_root_fast_path: get_bool("forced_root_fast_path", false)?,
            forced_chain: get_bool("forced_chain", false)?,
            max_forced_chain: get_usize("max_forced_chain", 64)?,
            mcts_solver: get_bool("mcts_solver", false)?,
            search_mode: get_str("search_mode", "selfplay")?,
            subtree_reuse: get("subtree_reuse", 0.25)?,
            num_reads: get_usize("num_reads", 200)?,
            seed: 0x5eed_1234_abcd_5678,
        })
    }
}

// ---------------------------------------------------------------------------
// Deterministic RNG (xorshift64* + Box-Muller + Marsaglia-Tsang gamma)
// ---------------------------------------------------------------------------

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed })
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    #[inline]
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn gaussian(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform().max(1e-12);
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    pub fn gamma(&mut self, alpha: f64) -> f64 {
        if alpha < 1.0 {
            // Use alpha+1 and thin.
            return self.gamma(alpha + 1.0) * self.uniform().powf(1.0 / alpha);
        }
        let d = alpha - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.gaussian();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v = v * v * v;
            let u = self.uniform();
            if u < 1.0 - 0.0331 * x * x * x * x {
                return d * v;
            }
            if u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
                return d * v;
            }
        }
    }

    /// Draw a Dirichlet(alpha_vec) sample.
    pub fn dirichlet(&mut self, alpha: &[f32]) -> Vec<f32> {
        let mut g: Vec<f64> = alpha.iter().map(|&a| self.gamma(a as f64)).collect();
        let sum: f64 = g.iter().sum();
        if sum <= 0.0 {
            return vec![0.0; alpha.len()];
        }
        for v in g.iter_mut() {
            *v /= sum;
        }
        g.iter().map(|&x| x as f32).collect()
    }
}

// ---------------------------------------------------------------------------
// Search node (arena)
// ---------------------------------------------------------------------------

struct SearchNode {
    board: Board,
    move_: Option<i32>,
    parent: Option<usize>,
    parent_slot: usize,
    is_expanded: bool,
    children: Vec<Option<usize>>,
    action_idxes: Vec<i32>,
    action_to_slot: HashMap<i32, usize>,
    child_priors: Vec<f32>,
    child_total_value: Vec<f32>,
    child_number_visits: Vec<f32>,
    add_root_noise: bool,
    terminal_known: bool,
    terminal: Option<f32>,
    /// Proven win/loss from THIS node's side to move (mcts_solver only).
    /// Some(+1.0) = side to move wins; Some(-1.0) = side to move loses;
    /// None = not proven (unknown or draw). Draws are never proven.
    proven: Option<f32>,
}

impl SearchNode {
    fn terminal_value(&mut self) -> Option<f32> {
        if !self.terminal_known {
            self.terminal = terminal::terminal_value(&self.board);
            self.terminal_known = true;
        }
        self.terminal
    }
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

pub struct Search {
    nodes: Vec<SearchNode>,
    root: usize,
    root_visits: f32,
    root_total: f32,
    pub params: SearchParams,
    pub infer: Py<PyAny>,
    rng: Rng,
    tt: TranspositionTable,
    // timing accumulator (milliseconds)
    t_select_leaf: f64,
    t_child_copy: f64,
    t_expand_moves: f64,
    t_expand_priors: f64,
    t_batch_encode: f64,
    t_network: f64,
    t_backup: f64,
    t_terminal: f64,
    t_best_move: f64,
    inference_count: u64,
    /// Accepted subtree-reuse promotions (read-only diagnostic accessor).
    reuse_count: u64,
    /// Forced-root shortcuts taken this run (root has exactly one legal move).
    forced_root_shortcuts: u64,
    /// Select-leaf simulations performed on a reused root subtree this run.
    reads_on_reused_root: u64,
    /// Total forced-chain steps walked this run (forced_chain flag).
    forced_chain_steps: u64,
    /// Nodes proven a win for the side to move (mcts_solver flag).
    proven_wins: u64,
    /// Nodes proven a loss for the side to move (mcts_solver flag).
    proven_losses: u64,
    /// True when the current root was promoted from a retained subtree.
    root_reused: bool,
}

pub struct SearchOutput {
    pub best_action: i32,
    pub policy: Vec<f32>,
    pub q: f32,
    pub root_visits: f32,
    /// Result provenance: "searched" (normal run), "search_skipped_forced_root"
    /// (forced-root fast path: 1 simulation, no tree exploration), or
    /// "terminal_root" (terminal root: no legal moves, best_action = -1).
    pub status: String,
    /// Select-leaf simulations actually performed this run (never fabricated).
    pub simulations: u64,
    pub timings: Vec<(String, f64)>,
}

impl Search {
    pub fn new(params: SearchParams, infer: Py<PyAny>, seed: u64) -> Search {
        let mut params = params;
        params.seed = seed;
        Search {
            nodes: Vec::new(),
            root: 0,
            root_visits: 0.0,
            root_total: 0.0,
            rng: Rng::new(seed),
            tt: TranspositionTable::new(params.tt_capacity),
            infer,
            params,
            t_select_leaf: 0.0,
            t_child_copy: 0.0,
            t_expand_moves: 0.0,
            t_expand_priors: 0.0,
            t_batch_encode: 0.0,
            t_network: 0.0,
            t_backup: 0.0,
            t_terminal: 0.0,
            t_best_move: 0.0,
            inference_count: 0,
            reuse_count: 0,
            forced_root_shortcuts: 0,
            reads_on_reused_root: 0,
            forced_chain_steps: 0,
            proven_wins: 0,
            proven_losses: 0,
            root_reused: false,
        }
    }

    fn reset_timers(&mut self) {
        self.t_select_leaf = 0.0;
        self.t_child_copy = 0.0;
        self.t_expand_moves = 0.0;
        self.t_expand_priors = 0.0;
        self.t_batch_encode = 0.0;
        self.t_network = 0.0;
        self.t_backup = 0.0;
        self.t_terminal = 0.0;
        self.t_best_move = 0.0;
        self.inference_count = 0;
        // Per-run counters (reuse_count is cumulative and intentionally not reset).
        self.forced_root_shortcuts = 0;
        self.reads_on_reused_root = 0;
        self.forced_chain_steps = 0;
        self.proven_wins = 0;
        self.proven_losses = 0;
    }

    /// Build a fresh root by replaying moves from a start FEN.
    pub fn set_position(&mut self, start_fen: &str, moves: &[String]) -> Result<(), String> {
        // Position jump (new game / non-retained tree): drop the TT so a long
        // run cannot accumulate stale positions from previous games. Entries
        // would still be valid (Zobrist-keyed, path-independent) but unused.
        self.tt.clear();
        let mut board = Board::from_fen(start_fen)?;
        for s in moves {
            board.push_uci(s)?;
        }
        self.nodes.clear();
        self.root_visits = 0.0;
        self.root_total = 0.0;
        let root = SearchNode {
            board,
            move_: None,
            parent: None,
            parent_slot: usize::MAX,
            is_expanded: false,
            children: Vec::new(),
            action_idxes: Vec::new(),
            action_to_slot: HashMap::new(),
            child_priors: Vec::new(),
            child_total_value: Vec::new(),
            child_number_visits: Vec::new(),
            add_root_noise: self.params.add_root_noise,
            terminal_known: false,
            terminal: None,
            proven: None,
        };
        self.nodes.push(root);
        self.root = 0;
        Ok(())
    }

    /// True when the current root board matches the given position (used for
    /// subtree reuse across moves).
    pub fn root_matches(&self, start_fen: &str, moves: &[String]) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let mut b = match Board::from_fen(start_fen) {
            Ok(b) => b,
            Err(_) => return false,
        };
        for s in moves {
            if b.push_uci(s).is_err() {
                return false;
            }
        }
        Self::position_compatible(&b, &self.nodes[self.root].board)
    }

    /// Subtree-reuse compatibility between a replayed query position and the
    /// retained root board.
    ///
    /// The retained subtree carries priors/values evaluated with the encoder's
    /// halfmove-clock plane (plane 14) and terminal flags derived from the
    /// 50/75-move counters, and each retained board carries the key history of
    /// the path that built it. Matching therefore requires BOTH:
    ///
    /// - clock-aware `eval_key()` — rejects a transposed position reached with
    ///   a different halfmove clock (the TT defect class, mirrored here), and
    /// - identical repetition history — rejects a different path to the same
    ///   placement+clock, which would otherwise reuse evaluated state across
    ///   paths (the graph-history interaction problem).
    ///
    /// Callers always pass the game-start FEN plus the full move list
    /// (`NativeSearchHandle.search`), so a legitimate continuation satisfies
    /// both conditions; anything stricter would only disable reuse.
    fn position_compatible(query: &Board, retained: &Board) -> bool {
        query.eval_key() == retained.eval_key() && query.key_history == retained.key_history
    }

    /// Subtree reuse: if `action` was explored, promote that child as the new
    /// root with probability `reuse_prob`.
    pub fn advance(&mut self, action: i32, reuse_prob: f32) {
        let reuse = self.rng.uniform() < reuse_prob as f64;
        if reuse {
            let root = self.root;
            if let Some(&slot) = self.nodes[root].action_to_slot.get(&action) {
                if let Some(child) = self.nodes[root].children[slot] {
                    let child_total = self.nodes[root].child_total_value[slot];
                    let child_visits_sum: f32 = self.nodes[child].child_number_visits.iter().sum();
                    // Detach the child and promote it to root.
                    self.nodes[child].parent = None;
                    self.nodes[child].parent_slot = usize::MAX;
                    self.nodes[child].move_ = None;
                    self.root_visits = child_visits_sum.max(1.0);
                    self.root_total = child_total;
                    self.root = child;
                    self.reuse_count += 1;
                    self.root_reused = true;
                    return;
                }
            }
        }
        // No reuse: drop the tree; next set_position rebuilds.
        self.nodes.clear();
        self.root = 0;
        self.root_visits = 0.0;
        self.root_total = 0.0;
    }

    fn node(&self, i: usize) -> &SearchNode {
        &self.nodes[i]
    }

    /// Structural expansion of a forced root (exactly one legal move,
    /// nonterminal — callers must have checked both). Attaches the sole child
    /// so the clamped single simulation selects and evaluates it through the
    /// normal select_leaf/evaluate_leaf_batch/backup machinery. No NN eval is
    /// spent on the root itself and no Dirichlet noise is drawn: the resulting
    /// policy is one-hot over the single action regardless, so noise is a
    /// no-op there. Subtree reuse is preserved: the child stays attached, so a
    /// subsequent ``advance(sole_action)`` promotes it exactly like after a
    /// normal search.
    fn expand_forced_root(&mut self, action: i32) {
        let root = self.root;
        let (board, add_root_noise) = {
            let n = &self.nodes[root];
            (n.board.clone(), n.add_root_noise)
        };
        let mv = movegen::decode_action(action, &board);
        let mut child_board = board;
        child_board.make_move(mv);
        let child = SearchNode {
            board: child_board,
            move_: Some(action),
            parent: Some(root),
            parent_slot: 0,
            is_expanded: false,
            children: Vec::new(),
            action_idxes: Vec::new(),
            action_to_slot: HashMap::new(),
            child_priors: Vec::new(),
            child_total_value: Vec::new(),
            child_number_visits: Vec::new(),
            add_root_noise,
            terminal_known: false,
            terminal: None,
            proven: None,
        };
        self.nodes.push(child);
        let child_idx = self.nodes.len() - 1;
        let n = self.node_mut(root);
        n.is_expanded = true;
        n.action_idxes = vec![action];
        n.action_to_slot = HashMap::from([(action, 0usize)]);
        n.child_priors = vec![1.0f32];
        n.child_total_value = vec![0.0f32];
        n.child_number_visits = vec![0.0f32];
        n.children = vec![Some(child_idx)];
    }

    fn node_mut(&mut self, i: usize) -> &mut SearchNode {
        &mut self.nodes[i]
    }

    #[inline]
    fn visits(&self, i: usize) -> f32 {
        let n = &self.nodes[i];
        match n.parent {
            Some(p) => self.nodes[p].child_number_visits[n.parent_slot],
            None => self.root_visits,
        }
    }

    #[inline]
    fn total(&self, i: usize) -> f32 {
        let n = &self.nodes[i];
        match n.parent {
            Some(p) => self.nodes[p].child_total_value[n.parent_slot],
            None => self.root_total,
        }
    }

    #[inline]
    fn add_visits(&mut self, i: usize, delta: f32) {
        let (parent, slot) = {
            let n = &self.nodes[i];
            (n.parent, n.parent_slot)
        };
        match parent {
            Some(p) => self.nodes[p].child_number_visits[slot] += delta,
            None => self.root_visits += delta,
        }
    }

    #[inline]
    fn add_total(&mut self, i: usize, delta: f32) {
        let (parent, slot) = {
            let n = &self.nodes[i];
            (n.parent, n.parent_slot)
        };
        match parent {
            Some(p) => self.nodes[p].child_total_value[slot] += delta,
            None => self.root_total += delta,
        }
    }

    fn parent_q(&self, i: usize) -> f32 {
        let n = &self.nodes[i];
        if n.parent.is_none() {
            return 0.0;
        }
        let v = self.visits(i).max(1.0);
        -self.total(i) / v
    }

    fn child_scores(&self, i: usize) -> Vec<f32> {
        let n = &self.nodes[i];
        let nv = n.child_number_visits.len();
        let mut q = vec![0.0f32; nv];
        for k in 0..nv {
            if n.child_number_visits[k] > 0.0 {
                q[k] = n.child_total_value[k] / n.child_number_visits[k];
            }
        }
        if !n.action_idxes.is_empty() {
            let parent_q = self.parent_q(i);
            let mut explored_prior = 0.0f32;
            for k in 0..nv {
                if n.child_number_visits[k] > 0.0 {
                    explored_prior += n.child_priors[k];
                }
            }
            let fpu = parent_q - self.params.fpu_reduction * (explored_prior.max(0.0)).sqrt();
            for k in 0..nv {
                if n.child_number_visits[k] <= 0.0 {
                    q[k] = fpu;
                }
            }
        }
        let parent_visits = self.visits(i).max(1.0);
        let u_scale = self.params.c_puct * parent_visits.sqrt();
        let mut scores = vec![0.0f32; nv];
        for k in 0..nv {
            let u = u_scale * n.child_priors[k].max(0.0) / (1.0 + n.child_number_visits[k]);
            scores[k] = q[k] + u;
        }
        scores
    }

    fn best_child(&self, i: usize) -> i32 {
        let n = &self.nodes[i];
        if n.action_idxes.is_empty() {
            panic!("no legal moves from position");
        }
        let scores = self.child_scores(i);
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (k, &s) in scores.iter().enumerate() {
            if s > best_v {
                best_v = s;
                best = k;
            }
        }
        n.action_idxes[best]
    }

    fn maybe_add_child(&mut self, i: usize, action: i32) -> usize {
        let copy_t0 = Instant::now();
        let child_idx;
        let parent = i;
        {
            let n = &self.nodes[parent];
            if let Some(&slot) = n.action_to_slot.get(&action) {
                if let Some(c) = n.children[slot] {
                    child_idx = c;
                    self.t_child_copy += ms(copy_t0);
                    return child_idx;
                }
                // create
                let mut child_board = n.board.clone();
                let mv = movegen::decode_action(action, &child_board);
                child_board.make_move(mv);
                let child = SearchNode {
                    board: child_board,
                    move_: Some(action),
                    parent: Some(parent),
                    parent_slot: slot,
                    is_expanded: false,
                    children: Vec::new(),
                    action_idxes: Vec::new(),
                    action_to_slot: HashMap::new(),
                    child_priors: Vec::new(),
                    child_total_value: Vec::new(),
                    child_number_visits: Vec::new(),
                    add_root_noise: n.add_root_noise,
                    terminal_known: false,
                    terminal: None,
                    proven: None,
                };
                self.nodes.push(child);
                let idx = self.nodes.len() - 1;
                self.nodes[parent].children[slot] = Some(idx);
                child_idx = idx;
            } else {
                panic!("action not legal in tree node");
            }
        }
        self.t_child_copy += ms(copy_t0);
        child_idx
    }

    fn expand(&mut self, i: usize, child_priors: &[f32]) {
        let t0 = Instant::now();
        let action_idxs = {
            let board = self.node(i).board.clone();
            // Keep python-chess move-generation order (slot order affects
            // tie-breaking and the visit-based policy layout).
            movegen::legal_action_indices(&board)
        };
        self.t_expand_moves += ms(t0);
        let t1 = Instant::now();

        if action_idxs.is_empty() {
            let n = self.node_mut(i);
            n.is_expanded = false;
            n.action_idxes.clear();
            n.action_to_slot.clear();
            return;
        }

        // Gather + clamp the raw priors at the legal actions, then hand off to
        // the shared normalization/noise core (same math as expand_sparse).
        let raw: Vec<f32> = action_idxs
            .iter()
            .map(|&a| child_priors[a as usize].max(0.0))
            .collect();
        self.expand_core(i, action_idxs, raw);
        self.t_expand_priors += ms(t1);
    }

    /// Sparse expansion straight from a TT entry (legal action indices +
    /// clean raw priors, parallel slices). Replaces the previous TT-hit path
    /// that scattered the priors into a dense MOVE_REPRESENTATION_SIZE vector
    /// and immediately re-gathered the legal subset. The stored priors are
    /// exactly the clamped values gathered at store time, so this produces
    /// bit-identical priors to the old round trip (same clamp, same
    /// normalization, same Dirichlet draw count/order — the dense
    /// reconstruction never drew randomness).
    fn expand_sparse(&mut self, i: usize, actions: &[i32], raw_priors: &[f32]) {
        debug_assert_eq!(actions.len(), raw_priors.len(), "TT actions/priors misaligned");
        let t1 = Instant::now();
        if actions.is_empty() {
            let n = self.node_mut(i);
            n.is_expanded = false;
            n.action_idxes.clear();
            n.action_to_slot.clear();
            return;
        }
        let action_idxs = actions.to_vec();
        let raw: Vec<f32> = raw_priors.iter().map(|&p| p.max(0.0)).collect();
        self.expand_core(i, action_idxs, raw);
        self.t_expand_priors += ms(t1);
    }

    /// Shared expansion core: normalize the raw legal priors, apply root
    /// Dirichlet noise when applicable, and fill the node's slot arrays.
    fn expand_core(&mut self, i: usize, action_idxs: Vec<i32>, mut legal_priors: Vec<f32>) {
        let prior_sum: f32 = legal_priors.iter().sum();
        if prior_sum > 0.0 {
            for p in legal_priors.iter_mut() {
                *p /= prior_sum;
            }
        } else {
            let u = 1.0 / action_idxs.len() as f32;
            for p in legal_priors.iter_mut() {
                *p = u;
            }
        }

        let is_root = self.node(i).parent.is_none();
        if self.node(i).add_root_noise && is_root && self.params.dirichlet_epsilon > 0.0 {
            let alpha = self.params.dirichlet_alpha;
            let n_actions = action_idxs.len();
            let alpha_vec = vec![alpha; n_actions];
            let noise = self.rng.dirichlet(&alpha_vec);
            let eps = self.params.dirichlet_epsilon;
            for k in 0..n_actions {
                legal_priors[k] = (1.0 - eps) * legal_priors[k] + eps * noise[k];
            }
        }

        let n = self.node_mut(i);
        n.is_expanded = true;
        n.action_idxes = action_idxs.clone();
        n.action_to_slot = action_idxs.iter().enumerate().map(|(s, &a)| (a, s)).collect();
        n.child_priors = legal_priors;
        n.child_total_value = vec![0.0; n.action_idxes.len()];
        n.child_number_visits = vec![0.0; n.action_idxes.len()];
        n.children = vec![None; n.action_idxes.len()];
    }

/// Whether select_leaf may take one more forced-chain step.
fn forced_chain_can_step(flag: bool, legal_count: usize, steps: usize, cap: usize) -> bool {
    flag && legal_count == 1 && steps < cap
}

    fn select_leaf(&mut self) -> usize {
        let t0 = Instant::now();
        let mut current = self.root;
        self.add_visits(current, 1.0);
        let mut forced_chain_steps_this_leaf = 0usize;
        loop {
            let (is_expanded, terminal) = {
                let n = &mut self.nodes[current];
                // Compute + cache the terminal value for expanded nodes, exactly
                // like python-chess's `get_terminal_value()` in the while
                // condition of select_leaf.
                let term = if n.is_expanded { n.terminal_value() } else { None };
                (n.is_expanded, term)
            };
            if !is_expanded || terminal.is_some() {
                break;
            }
            // Forced-chain extension: walk nodes with exactly one legal move
            // without an NN eval, up to forced_chain_max steps.
            if Self::forced_chain_can_step(
                self.params.forced_chain,
                self.nodes[current].action_idxes.len(),
                forced_chain_steps_this_leaf,
                self.params.max_forced_chain,
            ) {
                let sole_action = self.nodes[current].action_idxes[0];
                if let Some(&slot) = self.nodes[current].action_to_slot.get(&sole_action) {
                    if let Some(child) = self.nodes[current].children[slot] {
                        current = child;
                        forced_chain_steps_this_leaf += 1;
                        self.forced_chain_steps += 1;
                        continue;
                    }
                }
            }
            let best = self.best_child(current);
            let vl = self.params.virtual_loss;
            if vl > 0.0 && self.params.enable_batching {
                let slot = *self
                    .node(current)
                    .action_to_slot
                    .get(&best)
                    .expect("best child slot");
                let n = self.node_mut(current);
                n.child_number_visits[slot] += vl;
                n.child_total_value[slot] -= vl;
            }
            let child = self.maybe_add_child(current, best);
            self.add_visits(child, 1.0);
            current = child;
        }
        self.t_select_leaf += ms(t0);
        current
    }

    fn backup(&mut self, leaf: usize, value_estimate: f32) {
        let t0 = Instant::now();
        let mut value = value_estimate;
        let mut current = leaf;
        loop {
            self.add_total(current, -value);
            value = -value;
            match self.nodes[current].parent {
                Some(p) => current = p,
                None => break,
            }
        }
        self.t_backup += ms(t0);
        if self.params.mcts_solver {
            self.update_proven(leaf);
        }
    }

    /// Recompute `proven` for `node` from its children's proven values (bottom-up).
    /// Returns the previous proven option so callers can count transitions.
    /// Pure proven-value rule for one node (mcts_solver).
    /// `terminal` is this node's exact terminal value (None if nonterminal);
    /// `child_proven` holds one entry per legal child slot (None = unexplored
    /// or unknown, Some(0.0) = draw).
    fn proven_from_children(terminal: Option<f32>, child_proven: &[Option<f32>]) -> Option<f32> {
        if let Some(tv) = terminal {
            return if tv > 0.0 { Some(1.0) } else { None };
        }
        if child_proven.is_empty() {
            return None;
        }
        let mut any_child_loss = false;
        let mut all_children_win = true;
        for child in child_proven {
            match child {
                Some(-1.0) => any_child_loss = true,
                Some(1.0) => {}
                _ => all_children_win = false,
            }
        }
        if any_child_loss {
            Some(1.0)
        } else if all_children_win {
            Some(-1.0)
        } else {
            None
        }
    }

    /// Recompute `proven` for `node` from its children's proven values (bottom-up).
    /// Returns the new proven option so callers can count transitions.
    fn recompute_proven(&mut self, node: usize) -> Option<f32> {
        let terminal = self.nodes[node].terminal;
        let child_proven: Vec<Option<f32>> = self.nodes[node]
            .children
            .iter()
            .map(|slot| slot.map(|child| self.nodes[child].proven).unwrap_or(None))
            .collect();
        let proven = Self::proven_from_children(terminal, &child_proven);
        self.nodes[node].proven = proven;
        proven
    }

    /// Walk from `leaf` up to the root, recomputing `proven` bottom-up
    /// (mcts_solver only). Counts first-time proven transitions.
    fn update_proven(&mut self, leaf: usize) {
        if !self.params.mcts_solver {
            return;
        }
        let mut path: Vec<usize> = Vec::new();
        let mut current = leaf;
        loop {
            path.push(current);
            match self.nodes[current].parent {
                Some(p) => current = p,
                None => break,
            }
        }
        // Path is leaf -> root; process root last so children are done first.
        for &node in path.iter().rev() {
            let old = self.nodes[node].proven; // Option<f32> is Copy
            let new_proven = self.recompute_proven(node);
            if old.is_none() && new_proven.is_some() {
                match new_proven {
                    Some(1.0) => self.proven_wins += 1,
                    Some(-1.0) => self.proven_losses += 1,
                    _ => {}
                }
            }
        }
    }

    /// Reverse virtual losses along the path from leaf up to (but excluding)
    /// the root's edge — mirrors `_evaluate_leaf_batch`.
    fn undo_virtual_loss(&mut self, leaf: usize) {
        let vl = self.params.virtual_loss;
        if vl <= 0.0 {
            return;
        }
        let mut node = leaf;
        while let Some(p) = self.nodes[node].parent {
            let slot = self.nodes[node].parent_slot;
            let n = self.node_mut(p);
            n.child_number_visits[slot] -= vl;
            n.child_total_value[slot] += vl;
            node = p;
        }
    }

    /// Pure visit choice. With mcts_solver ON: prefer a child proven LOSS for
    /// its own side to move (a win for this node); otherwise avoid children
    /// proven WIN for their own side (a loss for this node) when any other
    /// child exists. Flag OFF is the original strict max-visit choice.
    fn choose_visited_slot(
        visits: &[f32],
        created: &[bool],
        proven: &[Option<f32>],
        mcts_solver: bool,
    ) -> usize {
        let is_loss = |k: usize| created.get(k).copied().unwrap_or(false) && proven.get(k) == Some(&Some(1.0));
        let is_win = |k: usize| created.get(k).copied().unwrap_or(false) && proven.get(k) == Some(&Some(-1.0));
        let mut allow = vec![true; visits.len()];
        if mcts_solver {
            let mut best_win: Option<(usize, f32)> = None;
            for (k, &v) in visits.iter().enumerate() {
                if is_win(k) && best_win.map_or(true, |(_, bv)| v > bv) {
                    best_win = Some((k, v));
                }
            }
            if let Some((k, _)) = best_win {
                return k;
            }
            if (0..visits.len()).any(|k| !is_loss(k)) {
                for (k, a) in allow.iter_mut().enumerate() {
                    *a = !is_loss(k);
                }
            }
        }
        let mut best = allow.iter().position(|&a| a).unwrap_or(0);
        let mut best_v = f32::NEG_INFINITY;
        for (k, &v) in visits.iter().enumerate() {
            if allow[k] && v > best_v {
                best_v = v;
                best = k;
            }
        }
        best
    }

    fn best_visited_move(&self) -> i32 {
        let root = &self.nodes[self.root];
        if root.action_idxes.is_empty() {
            // Terminal root: no legal moves exist, so there is no move to
            // report. The previous behavior panicked on the empty vec
            // (`legal[0]`); callers never search terminal roots, and a panic
            // across the pyo3 boundary aborts the process, so this returns a
            // documented -1 sentinel instead. Paired with status
            // "terminal_root" in SearchOutput.
            return -1;
        }
        let visits = &root.child_number_visits;
        if visits.is_empty() {
            return root.action_idxes[0];
        }
        let sum: f32 = visits.iter().sum();
        if sum <= 0.0 {
            return root.action_idxes[0];
        }
        let created: Vec<bool> = root.children.iter().map(|c| c.is_some()).collect();
        let proven: Vec<Option<f32>> = root
            .children
            .iter()
            .map(|c| c.map(|child| self.nodes[child].proven).unwrap_or(None))
            .collect();
        let best = Self::choose_visited_slot(visits, &created, &proven, self.params.mcts_solver);
        root.action_idxes[best]
    }

    /// Depth of a node = number of edges from the current root (C1.1).
    ///
    /// The TT persists across moves and the tree re-roots after every move,
    /// so "depth" must mean distance from the *current* root for
    /// depth-preferred replacement/eviction to be meaningful. Same parent
    /// walk as `undo_virtual_loss`; O(depth) integer hops, negligible next
    /// to an NN inference.
    fn depth_of(&self, leaf: usize) -> u8 {
        let mut d: u8 = 0;
        let mut node = leaf;
        while let Some(p) = self.nodes[node].parent {
            node = p;
            d = d.saturating_add(1);
        }
        d
    }

    /// Evaluate a batch of leaves via the Python NN callback.
    fn evaluate_leaf_batch(&mut self, py: Python<'_>, leaves: &[usize]) -> PyResult<()> {
        // Deduplicate by node index.
        let mut unique: Vec<usize> = Vec::new();
        let mut counts: Vec<usize> = Vec::new();
        let mut seen: HashMap<usize, usize> = HashMap::new();
        for &l in leaves {
            if let Some(&idx) = seen.get(&l) {
                counts[idx] += 1;
            } else {
                seen.insert(l, unique.len());
                unique.push(l);
                counts.push(1);
            }
        }

        let mut q_cache: HashMap<usize, f32> = HashMap::new();
        let mut need_inference: Vec<usize> = Vec::new();

        for &l in &unique {
            let key = self.node(l).board.eval_key();
            if let Some(entry) = self.tt.probe(key) {
                q_cache.insert(l, entry.q);
                if !entry.raw_priors.is_empty() {
                    // Sparse expansion directly from the TT entry — the old
                    // path reconstructed a dense MOVE_REPRESENTATION_SIZE
                    // vector just to re-gather the legal subset inside
                    // expand() (avoidable O(4672) round trip per hit).
                    let actions = entry.actions.clone();
                    let raw = entry.raw_priors.clone();
                    self.expand_sparse(l, &actions, &raw);
                }
                continue;
            }
            need_inference.push(l);
        }

        if !need_inference.is_empty() {
            let batch_t0 = Instant::now();
            let n = need_inference.len();
            let mut flat = Vec::with_capacity(n * 16 * 64);
            for &l in &need_inference {
                let board = self.node(l).board.clone();
                let mut buf = vec![0f32; 16 * 64];
                crate::encode::encode_board(&board, &mut buf);
                flat.extend_from_slice(&buf);
            }
            self.t_batch_encode += ms(batch_t0);

            let net_t0 = Instant::now();
            // Call infer(flat_array, n) -> (priors (n,4672) f32, q (n,) f32)
            let flat_arr = numpy::PyArray1::from_vec(py, flat);
            let n_obj: Bound<'_, PyAny> = n.into_pyobject(py)?.into_any();
            let args = PyTuple::new(py, [flat_arr.into_any().unbind(), n_obj.unbind()])?;
            let out = self.infer.call1(py, args)?;
            self.inference_count += n as u64;
            let tuple = out.bind(py).downcast::<PyTuple>()?;
            let priors_py: Bound<'_, numpy::PyArray2<f32>> = tuple.get_item(0)?.extract()?;
            let q_py: Bound<'_, numpy::PyArray1<f32>> = tuple.get_item(1)?.extract()?;
            let priors = unsafe { priors_py.as_slice()? };
            let qs = unsafe { q_py.as_slice()? };
            self.t_network += ms(net_t0);

            for (k, &l) in need_inference.iter().enumerate() {
                let q_val = qs[k];
                q_cache.insert(l, q_val);
                let priors_row = &priors[k * MOVE_REPRESENTATION_SIZE..(k + 1) * MOVE_REPRESENTATION_SIZE];
                self.expand(l, priors_row);
                // TT store with raw priors at legal actions.
                let key = self.node(l).board.eval_key();
                let actions = self.node(l).action_idxes.clone();
                if !actions.is_empty() {
                    let raw: Vec<f32> = actions.iter().map(|&a| priors_row[a as usize]).collect();
                    let depth = self.depth_of(l);
                    self.tt.store(key, q_val, raw, actions, depth);
                } else {
                    let depth = self.depth_of(l);
                    self.tt.store_q_only(key, q_val, depth);
                }
            }
        }

        for (k, &l) in unique.iter().enumerate() {
            let q_val = *q_cache.get(&l).expect("q cached");
            self.undo_virtual_loss(l);
            for _ in 0..counts[k] {
                self.backup(l, q_val);
            }
        }
        Ok(())
    }

    /// Accepted subtree-reuse promotions (diagnostic, no behavioural effect).
    pub fn reuse_count(&self) -> u64 {
        self.reuse_count
    }

    /// Current root node's slot arrays (action_idxes, priors, visits). Used to
    /// expose a UCTNode-compatible surface to Python (tests/inspection).
    pub fn root_stats(&self) -> (Vec<i32>, Vec<f32>, Vec<f32>) {
        let r = &self.nodes[self.root];
        (r.action_idxes.clone(), r.child_priors.clone(), r.child_number_visits.clone())
    }

    /// Current root node's per-slot child Q values (side-to-move / parent
    /// perspective), aligned with the arrays returned by `root_stats`.
    /// Unvisited slots report 0.0.
    pub fn root_child_qs(&self) -> Vec<f32> {
        let r = &self.nodes[self.root];
        let nv = r.child_number_visits.len();
        let mut q = vec![0.0f32; nv];
        for k in 0..nv {
            if r.child_number_visits[k] > 0.0 {
                q[k] = r.child_total_value[k] / r.child_number_visits[k];
            }
        }
        q
    }

    /// Forced-root shortcuts taken this run (root has exactly one legal move).
    pub fn forced_root_shortcuts(&self) -> u64 {
        self.forced_root_shortcuts
    }
    /// Select-leaf simulations performed on a reused root subtree this run.
    pub fn reads_on_reused_root(&self) -> u64 {
        self.reads_on_reused_root
    }
    /// Total forced-chain steps walked this run (forced_chain flag).
    pub fn forced_chain_steps(&self) -> u64 {
        self.forced_chain_steps
    }
    /// Nodes proven a win for the side to move (mcts_solver flag).
    pub fn proven_wins(&self) -> u64 {
        self.proven_wins
    }
    /// Nodes proven a loss for the side to move (mcts_solver flag).
    pub fn proven_losses(&self) -> u64 {
        self.proven_losses
    }
    /// Root node's proven value from the side to move (mcts_solver flag).
    pub fn root_proven(&self) -> Option<f32> {
        self.nodes[self.root].proven
    }
    /// Finite root value estimate (side to move), or NaN when no reads ran.
    pub fn root_value(&self) -> f32 {
        self.root_total / self.root_visits.max(1.0)
    }

    /// Run the search from the current root.
    pub fn run(&mut self, py: Python<'_>, num_reads: usize, add_root_noise: bool) -> PyResult<SearchOutput> {
        // root_reused is set by advance() between runs; capture it before the
        // per-run counters are reset.
        let was_reused = self.root_reused;
        self.root_reused = false;
        self.reset_timers();
        // Phase 6: the TT persists across moves (it is a path-independent
        // eval/prior cache); only the counters reset so per-search stats stay
        // meaningful. Cleared on position jumps in set_position().
        self.tt.reset_counters();
        self.nodes[self.root].add_root_noise = add_root_noise;
        self.nodes[self.root].terminal_known = false;
        self.nodes[self.root].terminal = None;
        self.root_visits = 0.0;
        self.root_total = 0.0;

        let mut num_reads = num_reads;
        let mut status = "searched".to_string();
        let mut simulations: u64 = 0;

        // Terminal + forced-root pre-checks happen before any NN work. The
        // root's terminal value is computed (and cached on the node) exactly
        // once here; the previous flow computed it at the first select_leaf
        // call site — same single computation, one step earlier, and it lets a
        // terminal root exit cleanly instead of reaching best_visited_move
        // with zero legal actions (which previously panicked).
        let terminal = self.nodes[self.root].terminal_value();
        if let Some(v) = terminal {
            let key = self.nodes[self.root].board.eval_key();
            let depth = self.depth_of(self.root);
            self.tt.store_q_only(key, v, depth);
            self.backup(self.root, v);
            self.root_visits = 1.0;
            self.root_total = -v;
            status = "terminal_root".to_string();
            simulations = 1;
            num_reads = 0;
        } else {
            let legal = if self.nodes[self.root].is_expanded {
                self.nodes[self.root].action_idxes.clone()
            } else {
                movegen::legal_action_indices(&self.nodes[self.root].board)
            };
            if legal.len() == 1 && self.params.forced_root_fast_path {
                // Forced-root fast path: attach the sole child structurally and
                // clamp the budget to ONE simulation (select + evaluate +
                // backup the forced child). All reported counters stay real:
                // simulations=1, NN evals=1, policy one-hot, q = the backed-up
                // single-child estimate (NOT a solved or deeply-searched value).
                self.expand_forced_root(legal[0]);
                num_reads = 1;
                status = "search_skipped_forced_root".to_string();
                // A forced root is a structural fast path, not a re-use of an
                // existing subtree: it must NOT count as reads_on_reused_root.
                self.forced_root_shortcuts += 1;
            } else if !self.nodes[self.root].is_expanded {
                let t0 = Instant::now();
                let leaf = self.select_leaf();
                simulations += 1;
                self.t_terminal += ms(t0);
                let value = self.nodes[leaf].terminal_value();
                if value.is_some() {
                    let v = value.unwrap();
                    let key = self.nodes[leaf].board.eval_key();
                    let depth = self.depth_of(leaf);
                    self.tt.store_q_only(key, v, depth);
                    self.backup(leaf, v);
                } else {
                    self.evaluate_leaf_batch(py, &[leaf])?;
                    num_reads = num_reads.saturating_sub(1);
                }
            }
        }

        // Reads performed on a reused root subtree. The forced-root shortcut
        // above has its own counter (forced_root_shortcuts) and is excluded.
        if was_reused && status == "searched" {
            self.reads_on_reused_root += num_reads as u64;
        }

        let mut leaf_batch: Vec<usize> = Vec::with_capacity(self.params.inference_batch_size);
        for i in 0..num_reads {
            let t0 = Instant::now();
            let leaf = self.select_leaf();
            simulations += 1;
            self.t_terminal += ms(t0);
            let value = self.nodes[leaf].terminal_value();
            if let Some(v) = value {
                let key = self.nodes[leaf].board.eval_key();
                let depth = self.depth_of(leaf);
                self.tt.store_q_only(key, v, depth);
                self.backup(leaf, v);
                continue;
            }
            leaf_batch.push(leaf);
            let flush = leaf_batch.len() >= self.params.inference_batch_size || i == num_reads - 1;
            if flush {
                self.evaluate_leaf_batch(py, &leaf_batch)?;
                leaf_batch.clear();
            }
        }

        let t0 = Instant::now();
        let best = self.best_visited_move();
        self.t_best_move += ms(t0);

        let root = &self.nodes[self.root];
        let mut policy = vec![0.0f32; MOVE_REPRESENTATION_SIZE];
        if !root.action_idxes.is_empty() {
            let visit_sum: f32 = root.child_number_visits.iter().sum();
            if visit_sum > 0.0 {
                for (k, &a) in root.action_idxes.iter().enumerate() {
                    policy[a as usize] = root.child_number_visits[k] / visit_sum;
                }
            } else {
                let u = 1.0 / root.action_idxes.len() as f32;
                for &a in &root.action_idxes {
                    policy[a as usize] = u;
                }
            }
        }

        let q = if self.root_visits > 0.0 {
            self.root_total / self.root_visits
        } else {
            0.0
        };

        let timings = vec![
            ("select_leaf".to_string(), self.t_select_leaf),
            ("child_copy_push".to_string(), self.t_child_copy),
            ("expand_legal_actions".to_string(), self.t_expand_moves),
            ("expand_priors".to_string(), self.t_expand_priors),
            ("batch_encode".to_string(), self.t_batch_encode),
            ("network_inference".to_string(), self.t_network),
            ("backup".to_string(), self.t_backup),
            ("terminal_check".to_string(), self.t_terminal),
            ("best_move".to_string(), self.t_best_move),
            ("inference_count".to_string(), self.inference_count as f64),
            // Per-run transposition-table hit counts (`reset` zeroes the counters
            // at the start of every `run`); these are counts, not seconds.
            ("tt_hits".to_string(), self.tt.hits_q as f64),
            ("tt_policy_hits".to_string(), self.tt.hits_policy as f64),
        ];

        Ok(SearchOutput {
            best_action: best,
            policy,
            q,
            root_visits: self.root_visits,
            status,
            simulations,
            timings,
        })
    }
}

#[inline]
fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1";

    fn replay(fen: &str, moves: &[&str]) -> Board {
        let mut b = Board::from_fen(fen).unwrap();
        for m in moves {
            b.push_uci(m).unwrap();
        }
        b
    }

    #[test]
    fn reuse_accepts_exact_continuation() {
        let a = replay(START_FEN, &["e2e4", "e7e5"]);
        let b = replay(START_FEN, &["e2e4", "e7e5"]);
        assert!(Search::position_compatible(&a, &b));
        let a0 = replay(START_FEN, &[]);
        let b0 = replay(START_FEN, &[]);
        assert!(Search::position_compatible(&a0, &b0));
    }

    #[test]
    fn reuse_rejects_cross_clock_same_placement() {
        let clock0 = Board::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
        let clock60 = Board::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 60 1").unwrap();
        // The pre-fix gate compared only the clock-free key and accepted this.
        assert_eq!(clock0.key(), clock60.key());
        assert!(!Search::position_compatible(&clock0, &clock60));
        // Same clock still reuses.
        let clock60b = Board::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 60 1").unwrap();
        assert!(Search::position_compatible(&clock60, &clock60b));
    }

    #[test]
    fn reuse_rejects_transposed_path_same_clock() {
        let via_kingside = replay(START_FEN, &["g1f3", "g8f6", "f3g1", "f6g8"]);
        let via_queenside = replay(START_FEN, &["b1c3", "b8c6", "c3b1", "c6b8"]);
        // Same placement, side to move, and halfmove clock: even the
        // clock-aware eval_key matches — only the history check rejects,
        // closing the graph-history interaction hole for subtree reuse.
        assert_eq!(via_kingside.key(), via_queenside.key());
        assert_eq!(via_kingside.eval_key(), via_queenside.eval_key());
        assert_ne!(via_kingside.key_history, via_queenside.key_history);
        assert!(!Search::position_compatible(&via_kingside, &via_queenside));
    }
    /// Walk the unique legal move while the forced-chain cap allows it.
    fn walk_forced(fen: &str, cap: usize) -> (usize, Board) {
        let mut b = Board::from_fen(fen).unwrap();
        let mut steps = 0usize;
        loop {
            if terminal::terminal_value(&b).is_some() {
                break;
            }
            let actions = movegen::legal_action_indices(&b);
            if !Search::forced_chain_can_step(true, actions.len(), steps, cap) {
                break;
            }
            let mv = movegen::decode_action(actions[0], &b);
            b.make_move(mv);
            steps += 1;
        }
        (steps, b)
    }

    #[test]
    fn forced_chain_cap_three_stops_and_leaf_needs_nn_eval() {
        // Seven consecutive single-legal-move positions; after four plies the
        // position is still nonterminal, so the leaf needs an NN eval.
        let fen = "R4b2/4np2/3p4/8/8/1PPP4/8/1N2r3 b - - 1 21";
        let (steps, board) = walk_forced(fen, 3);
        assert_eq!(steps, 3, "cap must stop the forced walk at 3");
        assert_eq!(
            terminal::terminal_value(&board),
            None,
            "leaf must be nonterminal, so the run would call the NN"
        );
        assert!(!Search::forced_chain_can_step(true, 1, 3, 3));
        assert!(Search::forced_chain_can_step(true, 1, 2, 3));
    }

    #[test]
    fn proven_any_child_loss_makes_parent_win() {
        assert_eq!(
            Search::proven_from_children(None, &[Some(-1.0), None]),
            Some(1.0)
        );
    }

    #[test]
    fn proven_all_children_win_makes_parent_loss() {
        assert_eq!(
            Search::proven_from_children(None, &[Some(1.0), Some(1.0)]),
            Some(-1.0)
        );
    }

    #[test]
    fn proven_mixed_or_unknown_not_proven() {
        assert_eq!(
            Search::proven_from_children(None, &[Some(1.0), None]),
            None
        );
        assert_eq!(
            Search::proven_from_children(None, &[Some(1.0), Some(-1.0), None]),
            Some(1.0)
        );
    }

    #[test]
    fn proven_draw_child_blocks_parent_loss() {
        assert_eq!(
            Search::proven_from_children(None, &[Some(0.0), Some(1.0)]),
            None
        );
    }

    #[test]
    fn proven_sign_flips_across_two_plies() {
        let grandchild = Search::proven_from_children(Some(1.0), &[]);
        assert_eq!(grandchild, Some(1.0));
        let parent = Search::proven_from_children(None, &[grandchild]);
        assert_eq!(parent, Some(-1.0), "parent of a win is a loss");
        let grandparent = Search::proven_from_children(None, &[parent]);
        assert_eq!(grandparent, Some(1.0), "grandparent wins");
    }

    #[test]
    fn forced_chain_terminal_exact_value_root_wins() {
        // Four forced plies end with the root side (White) winning.
        let fen = "7r/4p3/7n/4P1P1/8/8/8/8 w - - 1 23";
        let (steps, board) = walk_forced(fen, 64);
        assert_eq!(steps, 4);
        assert_eq!(terminal::terminal_value(&board), Some(1.0));
        let mut root_side_value = 1.0f32;
        for _ in 0..steps {
            root_side_value = -root_side_value;
        }
        assert_eq!(root_side_value, 1.0);
    }

    #[test]
    fn forced_chain_terminal_exact_value_root_loses() {
        // Three forced plies end with the root side (Black) losing.
        let fen = "4kb2/4p2p/6r1/8/8/2P2n2/3K4/8 b - - 3 41";
        let (steps, board) = walk_forced(fen, 64);
        assert_eq!(steps, 3);
        assert_eq!(terminal::terminal_value(&board), Some(1.0));
        let mut root_side_value = 1.0f32;
        for _ in 0..steps {
            root_side_value = -root_side_value;
        }
        assert_eq!(root_side_value, -1.0);
    }

    #[test]
    fn best_move_mcts_solver_prefers_win_and_avoids_loss() {
        // A proven win for the root (child proven loss) beats a 10-visit child.
        assert_eq!(
            Search::choose_visited_slot(
                &[10.0, 2.0],
                &[true, true],
                &[Some(1.0), Some(-1.0)],
                true
            ),
            1
        );
        // With no win, a proven-loss child is avoided when another exists.
        assert_eq!(
            Search::choose_visited_slot(&[10.0, 2.0], &[true, true], &[Some(1.0), None], true),
            1
        );
    }

    #[test]
    fn best_move_flag_off_is_visit_only() {
        assert_eq!(
            Search::choose_visited_slot(
                &[10.0, 2.0],
                &[true, true],
                &[Some(1.0), Some(-1.0)],
                false
            ),
            0
        );
    }

}
