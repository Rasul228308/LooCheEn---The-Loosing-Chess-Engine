//! Zobrist-keyed transposition table + eval cache for the native search.
//!
//! Replaces `transposition.TranspositionTable` + `EvalCache` on the native
//! path. Keyed by the board's 64-bit Zobrist key (never FEN strings), so TT
//! probes are hash lookups instead of `board.fen()` serialization.

use std::collections::HashMap;

#[allow(dead_code)]
pub struct TTEntry {
    pub q: f32,
    /// Raw priors at the legal action indices (empty when q-only).
    pub raw_priors: Vec<f32>,
    /// Legal action indices (parallel to raw_priors; empty when q-only).
    pub actions: Vec<i32>,
    pub depth: u8,
}

pub struct TranspositionTable {
    data: HashMap<u64, TTEntry>,
    capacity: usize,
    #[allow(dead_code)]
    pub probes: u64,
    #[allow(dead_code)]
    pub hits_q: u64,
    #[allow(dead_code)]
    pub hits_policy: u64,
    #[allow(dead_code)]
    pub stores: u64,
    #[allow(dead_code)]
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

    /// Store an entry. Replacement policy (depth-preferred, C1.1):
    ///
    /// - Same-key stores overwrite only when the new entry is at least as deep
    ///   as the existing one (the previous behavior overwrote unconditionally,
    ///   making the stored depth meaningless for reuse quality).
    /// - A q-only store never replaces an entry that carries raw priors: that
    ///   would silently destroy TT policy reuse (`hits_policy` reconstruction
    ///   at the probe site), regardless of depth.
    /// - A priors entry always beats a q-only entry at the same key (strictly
    ///   more informative), even if shallower.
    ///
    /// Eviction at capacity remains depth-preferred (drop the shallowest).
    /// NOTE: that eviction is an O(n) scan once the table is full — deferred
    /// until the pipeline run's stores/evictions counters show it matters.
    pub fn store(&mut self, key: u64, q: f32, raw_priors: Vec<f32>, actions: Vec<i32>, depth: u8) {
        self.stores += 1;
        if let Some(existing) = self.data.get(&key) {
            let new_has_priors = !raw_priors.is_empty();
            let existing_has_priors = !existing.raw_priors.is_empty();
            let replace = (depth >= existing.depth && (new_has_priors || !existing_has_priors))
                || (new_has_priors && !existing_has_priors);
            if replace {
                self.data.insert(key, TTEntry { q, raw_priors, actions, depth });
            }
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
        self.data.insert(key, TTEntry { q, raw_priors, actions, depth });
    }

    pub fn store_q_only(&mut self, key: u64, q: f32, depth: u8) {
        self.store(key, q, Vec::new(), Vec::new(), depth);
    }

    pub fn clear(&mut self) {
        self.data.clear();
        self.probes = 0;
        self.hits_q = 0;
        self.hits_policy = 0;
        self.stores = 0;
        self.evictions = 0;
    }

    /// Zero the probe/hit/store counters but keep the cached entries.
    ///
    /// Called from ``run()`` per search so per-search TT stats stay
    /// meaningful while the table persists across moves (Phase 6: TT is a
    /// path-independent eval/prior cache — entries are never invalid, so the
    /// per-move clear only destroyed cross-move reuse).
    pub fn reset_counters(&mut self) {
        self.probes = 0;
        self.hits_q = 0;
        self.hits_policy = 0;
        self.stores = 0;
        self.evictions = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tt(capacity: usize) -> TranspositionTable {
        TranspositionTable::new(capacity)
    }

    #[test]
    fn deeper_store_replaces_shallower() {
        let mut t = tt(10);
        t.store(1, 0.5, vec![0.9], vec![7], 2);
        t.store(1, 0.7, vec![0.8], vec![7], 5);
        let e = t.probe(1).unwrap();
        assert_eq!(e.depth, 5);
        assert_eq!(e.q, 0.7);
    }

    #[test]
    fn shallower_store_does_not_replace_deeper() {
        let mut t = tt(10);
        t.store(1, 0.5, vec![0.9], vec![7], 5);
        t.store(1, 0.7, vec![0.8], vec![7], 2);
        let e = t.probe(1).unwrap();
        assert_eq!(e.depth, 5);
        assert_eq!(e.q, 0.5);
    }

    #[test]
    fn q_only_never_replaces_priors_entry() {
        let mut t = tt(10);
        t.store(1, 0.5, vec![0.9], vec![7], 1);
        t.store_q_only(1, 0.99, 8);
        let e = t.probe(1).unwrap();
        assert!(!e.raw_priors.is_empty(), "priors destroyed by q-only store");
        assert_eq!(e.q, 0.5);
    }

    #[test]
    fn priors_entry_beats_q_only_even_if_shallower() {
        let mut t = tt(10);
        t.store_q_only(1, 0.3, 8);
        t.store(1, 0.5, vec![0.9], vec![7], 1);
        let e = t.probe(1).unwrap();
        assert!(!e.raw_priors.is_empty());
        assert_eq!(e.q, 0.5);
        assert_eq!(e.depth, 1);
    }

    #[test]
    fn q_only_depth_still_governs_q_only_replacement() {
        let mut t = tt(10);
        t.store_q_only(1, 0.3, 4);
        t.store_q_only(1, 0.9, 2);
        assert_eq!(t.probe(1).unwrap().q, 0.3);
        t.store_q_only(1, 0.7, 6);
        assert_eq!(t.probe(1).unwrap().q, 0.7);
    }

    #[test]
    fn eviction_drops_shallowest() {
        let mut t = tt(2);
        t.store(1, 0.1, Vec::new(), Vec::new(), 3);
        t.store(2, 0.2, Vec::new(), Vec::new(), 7);
        // Table full; storing a deeper entry must evict key 1 (depth 3).
        t.store(3, 0.3, Vec::new(), Vec::new(), 9);
        assert!(t.probe(1).is_none());
        assert!(t.probe(2).is_some());
        assert!(t.probe(3).is_some());
        assert_eq!(t.evictions, 1);
    }

    #[test]
    fn stats_counters_track() {
        let mut t = tt(10);
        t.store(1, 0.5, vec![0.9], vec![7], 1);
        assert_eq!(t.stores, 1);
        assert!(t.probe(1).is_some());
        assert_eq!(t.probes, 1);
        assert_eq!(t.hits_q, 1);
        assert_eq!(t.hits_policy, 1);
        t.reset_counters();
        assert_eq!(t.probes, 0);
        assert_eq!(t.stores, 0);
    }
}
