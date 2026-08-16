//! Zobrist-keyed transposition table + eval cache for the native search.
//!
//! Replaces `transposition.TranspositionTable` + `EvalCache` on the native
//! path. Keyed by the board's 64-bit Zobrist key (never FEN strings), so TT
//! probes are hash lookups instead of `board.fen()` serialization.

use std::collections::HashMap;

pub struct TTEntry {
    pub key: u64,
    pub q: f32,
    /// Raw priors at the legal action indices (empty when q-only).
    pub raw_priors: Vec<f32>,
    /// Legal action indices (parallel to raw_priors; empty when q-only).
    pub actions: Vec<i32>,
    pub depth: u8,
    pub is_terminal: bool,
}

pub struct TranspositionTable {
    data: HashMap<u64, TTEntry>,
    capacity: usize,
    pub probes: u64,
    pub hits_q: u64,
    pub hits_policy: u64,
    pub stores: u64,
    pub evictions: u64,
}

impl TranspositionTable {
    pub fn new(capacity: usize) -> Self {
        TranspositionTable {
            data: HashMap::with_capacity((capacity.min(1 << 20)).min(65536).next_power_of_two()),
            capacity,
            probes: 0,
            hits_q: 0,
            hits_policy: 0,
            stores: 0,
            evictions: 0,
        }
    }

    pub fn probe(&mut self, key: u64) -> Option<&TTEntry> {
        self.probes += 1;
        match self.data.get(&key) {
            Some(e) => {
                self.hits_q += 1;
                if !e.raw_priors.is_empty() {
                    self.hits_policy += 1;
                }
                Some(e)
            }
            None => None,
        }
    }

    pub fn store(&mut self, key: u64, q: f32, raw_priors: Vec<f32>, actions: Vec<i32>, depth: u8, is_terminal: bool) {
        self.stores += 1;
        if self.data.contains_key(&key) {
            self.data.insert(
                key,
                TTEntry { key, q, raw_priors, actions, depth, is_terminal },
            );
            return;
        }
        if self.data.len() >= self.capacity {
            // Depth-preferred eviction (match legacy): drop the shallowest.
            if let Some((&shallowest, _)) = self
                .data
                .iter()
                .min_by(|(_, a), (_, b)| a.depth.cmp(&b.depth))
            {
                self.data.remove(&shallowest);
                self.evictions += 1;
            }
        }
        self.data.insert(
            key,
            TTEntry { key, q, raw_priors, actions, depth, is_terminal },
        );
    }

    pub fn store_q_only(&mut self, key: u64, q: f32) {
        self.store(key, q, Vec::new(), Vec::new(), 0, false);
    }

    pub fn clear(&mut self) {
        self.data.clear();
        self.probes = 0;
        self.hits_q = 0;
        self.hits_policy = 0;
        self.stores = 0;
        self.evictions = 0;
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }
}
