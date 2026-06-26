import dataclasses
from collections import OrderedDict
import numpy as np


class EvalCache:
    """Per-search evaluation cache keyed by board FEN string with LRU eviction."""
    
    def __init__(self, capacity=65536):
        self._data = OrderedDict()
        self._capacity = capacity
        self._probes = 0
        self._hits = 0
    
    def get(self, key):
        self._probes += 1
        if key in self._data:
            self._hits += 1
            self._data.move_to_end(key)
            return self._data[key]
        return None
    
    def put(self, key, q_value):
        if key in self._data:
            self._data[key] = float(q_value)
            self._data.move_to_end(key)
            return
        if len(self._data) >= self._capacity:
            self._data.popitem(last=False)
        self._data[key] = float(q_value)
    
    def clear(self):
        self._data.clear()
        self._probes = 0
        self._hits = 0
    
    def __len__(self):
        return len(self._data)
    
    def hit_rate(self):
        return 0.0 if self._probes <= 0 else self._hits / self._probes


@dataclasses.dataclass(slots=True)
class TTEntry:
    fen: str = ""
    q_value: float = 0.0
    raw_priors: np.ndarray | None = None
    action_indices: np.ndarray | None = None
    depth: int = 0
    is_terminal: bool = False


class TranspositionTable:
    """Full transposition table: stores (Q, P, legal_actions) per position.
    
    Uses depth-preferred LRU eviction. Designed as per-search by default.
    Stores raw priors at legal action indices only (not full 4672-vector).
    """
    
    def __init__(self, capacity=1_000_000):
        self._data: OrderedDict[str, TTEntry] = OrderedDict()
        self._capacity = capacity
        self._probes = 0
        self._hits_q = 0
        self._hits_policy = 0
        self._stores = 0
        self._evictions = 0
    
    def probe(self, fen: str) -> TTEntry | None:
        self._probes += 1
        entry = self._data.get(fen)
        if entry is None:
            return None
        self._data.move_to_end(fen)
        if entry.raw_priors is not None:
            self._hits_policy += 1
        self._hits_q += 1
        return entry
    
    def store(self, fen: str, q_value: float,
              raw_priors: np.ndarray = None,
              action_indices: np.ndarray = None,
              depth: int = 0,
              is_terminal: bool = False):
        self._stores += 1
        entry = TTEntry(
            fen=fen, q_value=q_value,
            raw_priors=raw_priors,
            action_indices=action_indices,
            depth=depth, is_terminal=is_terminal,
        )
        if fen in self._data:
            self._data[fen] = entry
            self._data.move_to_end(fen)
            return
        while len(self._data) >= self._capacity:
            shallowest = min(self._data, key=lambda k: self._data[k].depth)
            del self._data[shallowest]
            self._evictions += 1
        self._data[fen] = entry
    
    def store_q_only(self, fen: str, q_value: float):
        self.store(fen, q_value, depth=0)
    
    def clear(self):
        self._data.clear()
        self._probes = 0
        self._hits_q = 0
        self._hits_policy = 0
        self._stores = 0
        self._evictions = 0
    
    def stats(self) -> dict:
        return {
            "size": len(self._data),
            "capacity": self._capacity,
            "probes": self._probes,
            "hits_q": self._hits_q,
            "hits_policy": self._hits_policy,
            "stores": self._stores,
            "evictions": self._evictions,
            "hit_rate_q": self._hits_q / max(1, self._probes),
        }
    
    def __len__(self):
        return len(self._data)
