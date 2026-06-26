from collections import OrderedDict


class EvalCache:
    """Per-search evaluation cache keyed by board FEN string with LRU eviction.
    
    Stores q_value per unique position so that if the same position
    is reached via different move orders during a single search,
    we skip neural inference and reuse the cached evaluation.
    """
    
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
